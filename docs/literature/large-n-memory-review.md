# Scaling learned routing solvers to large N: a review focused on attention memory

Date: 2026-12-13. Scope: neural and learning-based routing (TSP, CVRP, VRPTW and
variants), with weight on 2024 to 2026 work and on how methods keep memory bounded as the
number of customers N grows. Paper list and local file names: [papers.md](papers.md).

This document describes the field and where COAgents sits in it. It deliberately stops
short of recommending changes to COAgents; it maps each technique to the part of the
COAgents memory budget it would address and records the evidence each paper gives.

## Contents

1. How this review was put together
2. Where COAgents spends memory (paper vs. code)
3. The field in one page
4. Techniques, grouped by the memory term they attack
   - 4.1 Within-solution attention, O(N^2) per solution
   - 4.2 N x N outputs (heatmaps, edge-score decoders)
   - 4.3 Attention or memory across visited solutions (search history)
   - 4.4 Shrinking what the network sees: decomposition and segment reduction
   - 4.5 Scaling the search procedure in learning-to-search methods
   - 4.6 Engineering-level memory savings
5. Per-paper catalogue
6. Where COAgents stands
7. Open questions for the synthesis step

---

## 1. How this review was put together

- **Sources.** arXiv API searches (title/abstract queries on large-scale VRP/TSP, neural
  combinatorial optimization + scale, learning to search + routing, improvement
  heuristics, linear attention + routing, time windows + large-scale, memory-augmented
  search), plus web searches for conference papers without preprints. All arXiv IDs were
  checked against the arXiv API. `papers.md` now indexes this review's papers together
  with those of [neural-co-review.md](neural-co-review.md); its years and venues follow
  the conventions described there (venue year, not first-preprint year).
- **Coverage.** 59 arXiv papers plus one NeurIPS 2026 paper without a preprint (LSSL).
  Older anchors (DACT 2021, L2D 2021, N2S 2022, gradient checkpointing 2016,
  FlashAttention-2 2023, Exphormer/SGFormer 2023) are included because COAgents uses or
  directly competes with them.
- **Reading depth.** Each catalogue entry is tagged:
  - **[M]** abstract plus several longer excerpts of the method and scaling sections
    (not a cover-to-cover read);
  - **[P]** abstract plus short keyword passages on complexity, memory and sparsification;
  - **[A]** abstract only, or summary from prior familiarity with the paper.

  Numbers quoted in the text come from the papers' own abstracts or passages. Claims tagged
  [A] should be checked against the PDF before being relied on.
- **Duplicate check.** "Boosting Neural Combinatorial Optimization for Large-Scale Vehicle
  Routing Problems" (ICLR 2025) is the published version of SIL (arXiv 2403.19561), with
  the same authors and code repository. The proceedings PDF is stored locally as
  `Luo2025_SIL_ICLR2025-proceedings.pdf`.

---

## 2. Where COAgents spends memory (paper vs. code)

The paper's complexity paragraph (Sec. 4.5) lists four costs: GGCN O(|E_PSG| d), PSG-level
attention O(K^2 d) with K <= 64, node/move decoders O(Kd + K|M|d), and the jump decoder
O(N^2 d) "per invocation". It concludes that the jump decoder is "the only term that grows
with instance size".

The code at `main` (commit 6deb4b92) has more terms that grow with N, and the PSG term is
larger than the paper states. These are observations from reading the code; peak
memory per tensor has not been measured yet.

| Term | Where | What the code builds | Scaling |
|---|---|---|---|
| PSG caps | `HyperHeuristic.py:66-67`, `historyHH.py:123-147` | `maxPSGsamples = 32` basins, `maxPSGsolutions = 96` solutions per basin (paper: 64). On every jump the previous basin is purged to its root-to-best path (`purge_sample`), so only the active basin can hold up to 96 | S <= 96 + 31 p, where p is the root-to-best path length of an old basin (not measured yet); hard cap 3072 |
| Which samples reach each network | `HyperHeuristic.py:293-302`, `:355-376`, `:427-432` | Moves model (`HeuristicNet`, every iteration): `history.sample()` converted to PSG2, which drops leaves reached by non-improving moves. Jump model (`E2ENet`, on jumps and beam steps): `history.sample()` with **all** basins; only one output row (`local_area + sol_id`) is used afterwards | the E2E cost scales with S, though one solution's output is consumed |
| PSG attention | `model/layerMaskedBlockTransformer.py:81-94` | Dense `H x S x S` score matrix over **all** solutions of all basins, then masks the off-block entries with `-inf` | O(H S^2), where block-diagonal attention would be O(H sum_b n_b^2); the dense version is about 32x larger at the caps |
| PSG value mixing | same file, line 107 | `einsum('h n m, h m l f -> n l h f')` with the dense S x S matrix over all N rows of every solution | O(H S^2 N F) compute |
| E2E (DACT) encoder | `model/layer_DACT.py:157-172`, `:76-80` | Only in `E2ENet` (`HeuristicNet` has GGCN and transformer layers only, `model/model.py:4-9, 93-95`). `batch_size = sum(n)`: every PSG solution is a batch element; two N x N attention maps per head (node and positional aspect), 4 heads, 3 layers (`model/layerE2E.py:88-90`) | O(S x 2 x 4 x N^2) per layer |
| Jump decoder | `model/layer_DACT.py:331-368` | `compatibility = zeros(sum(n), N, N, 2*heads)`, then an MLP over the last axis | O(S x N^2 x 8), for **every** PSG solution passed in, not one |
| Node/move decoders | `model/model.py` | linear in S and N | small |

Back-of-envelope sizes, fp32, one inference forward pass, N = 101. S is not measured yet,
so two values are shown: S = 700 (active basin of 96 plus 31 purged paths of about 20
solutions, an assumed length) and the hard cap S = 3072.

| Tensor | Formula | S = 700 | S = 3072 | Scaling with N |
|---|---|---|---|---|
| Dense PSG scores, per transformer layer | 16 x S^2 x 4 B | 31 MB | 0.6 GB (block-diagonal: 19 MB) | none |
| DACT attention maps, per layer (x3 layers) | S x 2 x 4 x N^2 x 4 B | 0.23 GB | 1.0 GB | N^2 |
| Jump-decoder compatibility tensor | S x N^2 x 8 x 4 B | 0.23 GB | 1.0 GB | N^2 |

At realistic S the per-solution N^2 terms in the jump model dominate, not the PSG
attention. At N = 1000 the two N^2 rows are about 100x larger: about 23 GB each at S = 700.
Softmax copies and, in training, stored activations add to this. The dense-masked PSG
attention matters only when the history is near its cap. The only measurements so far are in
[`docs/setup/local-mac.md`](../setup/local-mac.md), section 5: whole-process peak RSS of
about 2.4 GB on CPU for VRPTW N=100 over 200 iterations, rising with the iteration count,
with the jump model taking 7 to 15 % of solve time. They are not broken down per tensor,
so the figures above remain estimates.

So COAgents has three quadratic axes, and the literature below is organised by them:

- **(a) within a solution:** N^2 attention inside the DACT E2E module, once per PSG
  solution passed to the jump model;
- **(b) N x N output:** the jump decoder's edge-score tensor;
- **(c) across solutions:** S^2 attention over the search history, made worse by dense
  masking.

---

## 3. The field in one page

From 2023 to 2026 the field moved from "train on N = 100, hope it generalises" to methods
that run at N = 1K to 100K+, and in a few cases 10M (L2R). Five families did most of this:

1. **Light-encoder / heavy-decoder construction (LEHD, BQ-NCO, then SIL, ReLD, GELD, L2R).**
   These re-encode the remaining subproblem at each step. Scaling came from (i) restricting
   each step to the k nearest candidates, (ii) replacing N^2 attention by attention
   through a few representative nodes (SIL, DRHG), regional proxies (GELD) or clusters
   (SEAFormer), and (iii) self-improvement training so large-N labels are not needed.
   2026 work studies decoder scaling directly (depth beats width) and probes what heavy
   decoders compute.
2. **Local-view policies (ELG, INViT, DAR, ICAM, L2R).** Decisions depend mainly on a kNN
   neighbourhood around the current node, with normalised local coordinates, so a model
   trained at N = 100 sees similar inputs at N = 10K.
3. **Decomposition (L2D, H-TSP, GLOP, UDC, DualOpt, LocalEscaper, HyperNS, OD-Gear,
   L2Seg).** A coarse global policy, a clustering, or a learned segmenter splits the
   instance, and a small-N neural or classical solver handles pieces. L2Seg and DRHG
   compress the stable parts of the current solution into hypernodes or hyper-edges, so
   the network's input size depends on the size of the change, not on N.
4. **Heatmap + search (DIFUSCO, Fast T2T, DeepACO, UNiCS, LSSL, TinyRecursiveCO).** Edge
   scores are predicted only on a sparse kNN candidate graph (O(kN), not N^2) and consumed
   by MCTS, ACO, LKH-style or 2-opt search. SoftDist (ICML 2024) shows that a simple
   distance-based heatmap matches learned ones for MCTS on large TSP. Any heatmap claim
   therefore has to beat that baseline.
5. **Learning to search and improvement (DACT, N2S, NeuOpt, NDS, LRBS, NICO, DRHG, L2Seg,
   LSSL).** This is COAgents' own category. Recent work scales it by (i) feeding the
   network only the part of the solution that will change (NDS, DRHG, L2Seg), (ii)
   changing the incumbent's representation to size-independent edge tokens with no
   positional encoding (NICO), and (iii) inference-time search over the improvement policy
   (LRBS).

Two other lines matter for COAgents specifically:

- **History-aware search** (MARCO, MEMENTO, MIStar, Moco). These are the closest relatives
  of the PSG. None attends densely over all visited solutions. They store compact
  per-solution records and retrieve the top-k most similar entries, or aggregate statistics
  per node or action.
- **Time windows at scale** are rare. SEAFormer (VRPTW 1000+ nodes), NDS (VRPTW and PCVRP besides CVRP), L2Seg (VRPTW with LNS
  and HGS backbones), L2R (CVRPTW up to 10K, with other methods OOM beyond that) and CARM
  (multi-task including TW, N up to 1000) are the main data points. SEAFormer argues that
  cluster-first decomposition is awkward for VRPTW because a cluster's feasibility depends
  on arrival times set by the full route.

---

## 4. Techniques, grouped by the memory term they attack

### 4.1 Within-solution attention, O(N^2) per solution (COAgents axis a)

| Technique | How it bounds memory | Papers | Notes for transfer to an improvement setting |
|---|---|---|---|
| **kNN-restricted attention / candidate sets** | Each node attends to, or chooses among, its k nearest nodes: O(kN) | BQ-NCO (test-time 250-NN subgraph), INViT (nested kNN views), ELG (local kNN policy), EFormer (kNN sparse graph encoder), OD-Gear (kNN GAT, O(kN)), Node-Destroyer (k = 25 at N = 1000), Lischka et al. (kNN and 1-tree masks for transformers and GNNs), Moco (20/50-NN) | L2R shows that fixed kNN pruning drops needed long edges on clustered instances or under non-spatial constraints, and learns the reduction instead. Lischka et al. note kNN graphs can be disconnected; 1-trees avoid this. For VRPTW, spatial kNN ignores time compatibility. |
| **Representative-node ("aggregate then broadcast") linear attention** | A few representative tokens (start, destination, neighbours of the start, or learned virtual nodes) attend to all N nodes, then broadcast back: O(rN) | SIL (ICLR 2025, up to 100K nodes), DRHG (virtual representative nodes, same module family) | Built for construction decoders. DRHG uses it inside destroy-and-repair, which is closer to COAgents. |
| **Regional-proxy linear attention** | Nodes are pooled into R regions; attention goes node to region to node: O(nh) time and space | GELD (RALA; TSP up to 744,710 nodes with no divide-and-conquer) | GELD also uses a light global encoder with a heavy local decoder. |
| **Clustered / partitioned attention** | Attention only inside clusters of size M, using several radial/angular partitions for diversity: O(n) | SEAFormer (CPA; VRPTW and other real-world variants at 1000+ nodes; claims to be the first to solve 1000+ node real-world VRPs effectively) | Depot-anchored polar partitions fit the depot structure of VRPs. Tested with time windows. |
| **Attention-free mixing** | AFT-style operation replaces MHA in encoder and decoder | ICAM (AAFM; reports memory per method alongside gap) | — |
| **Distance-aware score reshaping** | Not a memory saving. Rescales attention scores by distance so large-N attention stays local and generalises | DAR, ESF (entropy-based scaling factor) | Cheap add-ons, relevant if kNN or full attention is kept. |
| **State-space models** | Mamba encoder plus S4-style decoder: linear memory in sequence length | ECO (TSP/CVRP; reports lower memory and higher throughput than transformer baselines) | ECO notes candidate scoring stays quadratic in autoregressive decoding. |
| **Size-independent solution encoding** | Incumbent encoded as L solution edges with scale-free features and no positional encoding; self-attention over edges stays O(L^2), but features do not drift with N | NICO (2-opt policy trained at N <= 100; 1.1% gap on TSP1000 vs 36% for the best prior learned improvement policy) | Directly relevant to the DACT-style cyclic positional encoding COAgents uses: NICO's factorial study finds edge tokens beat node tokens with positional encodings for size transfer. |
| **Compute reuse across steps** | Embeddings of the previous state are reused, so 3x fewer layers reach the same quality | Recurrent State Encoders (ECML PKDD 2026; also used inside LNS) | Consecutive PSG solutions differ by one move, which has the same structure. |
| **Geometry-grounded positional encoding** | No memory change; replaces index-based PE with distance-indexed cyclic and depot-angular PE | Routing PE (2026) | Relevant because COAgents' local features are 64-d cyclic PEs. |

The heavy-decoder line also has memory costs. LEHD could not be trained with RL because
of the heavy decoder's memory, and was trained by supervision. CARM (2026) notes the heavy
decoder's "large memory footprint". Decoder Scaling (2026) measures parameter, data and
compute efficiency from 1M to 150M parameters and finds depth beats width. "Understanding
Decision-Making Mechanisms in Neural Routing Solvers" (2026, not downloaded; arXiv
2609.36063) probes LEHD and finds it encodes several future actions.

### 4.2 N x N outputs: heatmaps and edge-score decoders (COAgents axis b)

| Technique | How it bounds memory | Papers |
|---|---|---|
| Sparse-graph heatmaps | Predict scores only on the edges of a kNN or candidate graph: O(kN) | DIFUSCO and Fast T2T (TSP up to 10K on sparse graphs), DeepACO, UDC (AGNN on a kNN graph), GLOP, UNiCS (gamma = 20 shortest edges per node, 25-layer sparse GNN), LSSL (heatmap on a sparse candidate graph, CVRP10K), Lischka et al. |
| Subgraph sampling then aggregation | Build a global sparse heatmap from many small subgraph predictions, never materialising R^{n x n} | HyperNS (names "multiple R^{n x n} matrices" as the main memory problem of heatmap methods) |
| Autoregressive pointer decoding instead of a full matrix | Score O(N) candidates per step, or O(k) with kNN, rather than N^2 at once | LEHD, BQ-NCO, SIL, INViT, ELG, L2R. COAgents' beam-search jump (Appendix C.4) already consumes the matrix row by row. |
| Destroy-and-repair instead of whole-solution generation | Generate only the destroyed part: output size scales with the number of removed customers | NDS (removes customers sequentially; going from 100 to 1000 customers costs +61% runtime and +23% memory), DRHG, L2D / Revisiting L2D, Node-Destroyer |
| Distance-only baseline | SoftDist: softmax over negative distances as a heatmap; no learned N x N at all | Xia et al. (ICML 2024 position paper) |

TinyRecursiveCO (2026) reports that T2T and Fast T2T sampling at n = 10000, and its own
TSP-10000 run with 40 rollouts, exceed 24 GB. Even sparse heatmap pipelines hit memory
limits around 10K nodes once many rollouts run in parallel.

### 4.3 Attention or memory across visited solutions (COAgents axis c)

| Paper | What is stored | How it is read | Memory bound |
|---|---|---|---|
| MARCO (IJCAI 2024; MaxCut, MIS, TSP up to 1200 nodes) | Every visited solution, in a memory shared across parallel search threads | Similarity search retrieves contextually relevant past solutions and aggregates them into the state embedding; the policy trades off quality against revisiting | Retrieval of top matches, not attention over the whole memory |
| MEMENTO (NeurIPS 2025 version) | Light-weight per-transition records (node, action, log-prob, return) | Retrieves records for the current node; an MLP turns them into logit corrections added to the base policy | Per-node lookup; architecture-agnostic; works for CVRP |
| MIStar (NeurIPS 2025; FJSP improvement search) | Compact incidence matrices of visited schedules (node attributes dropped to save storage) | Frobenius-inner-product similarity, top-K, soft voting into a "historical action embedding"; top-K similarity also penalises revisits in the reward | Top-K retrieval |
| Moco (meta-optimizer) | Search-state statistics such as budget left and best found so far | Fed as features to a learned update rule | Constant size |
| Exphormer, SGFormer, Polynormer (graph transformers) | — | Exphormer: sparse attention over graph edges + expander edges + virtual nodes. SGFormer: a single linear-attention layer is enough for large graphs. Polynormer: linear-time polynomial-expressive attention | O(V + E) or O(V) instead of O(V^2) |

No paper found attends over a growing set of thousands of whole solutions, each carrying
an N-row feature matrix, as COAgents does. The memory-augmented methods compress each
visited solution into a fixed-size record (a vector, an incidence matrix, or per-node
statistics) before it enters the policy.

### 4.4 Shrinking what the network sees: decomposition and segment reduction

| Approach | Mechanism | Papers and reported scale |
|---|---|---|
| Learned subproblem selection for a classical sub-solver | Network scores candidate subproblems (groups of routes); LKH/HGS solves the chosen one | L2D (CVRP to 3000), Revisiting L2D (2026; subproblem heuristics found by automatic design generalise better out of distribution than the trained network) |
| Learn to segment / aggregate stable parts | Predict which parts of the incumbent will not change; merge them into hypernodes so the solver works only on unstable parts | L2Seg (CVRP and VRPTW; 2x to 7x speed-up of LNS/HGS-style solvers; CVRPLib XXL up to 10K) |
| Hyper-graph reduction for neural repair | Consecutive intact edges become fixed hyper-edges (represented by their two endpoints); the model only repairs the destroyed part | DRHG (TSP up to 10K; CVRP competitive) |
| Global partition + local neural solver | Coarse heatmap or clustering splits the instance; a small-N model solves each part | H-TSP, GLOP (real time, large scale), UDC (unified, many CO problems, up to 10K), DualOpt (grid then path-based divide-and-optimise), HyperNS (supernodes + hyper tour) |
| Regional reconstruction | Re-optimise regions, not just subsequences, to escape local optima | LocalEscaper (TSP to 100K) |
| Distil decomposition into a single model | Train a kNN-GAT policy against HGS + barycenter clustering, then infer without clustering | OD-Gear (CVRP 10K) |
| Instance-level projection | Map large test instances toward the training distribution at test time, no retraining | TTPL (TSP/CVRP to 100K; projection found by automated design) |

For VRPTW: SEAFormer's argument against cluster-first decomposition (feasibility depends
on arrival times set by the whole route) applies to the partition family. L2Seg's
segment-freezing has been tested on VRPTW.

### 4.5 Scaling the search procedure in learning-to-search methods

- **DACT (2021), N2S (2022), NeuOpt (2023).** These are the lineage of COAgents' E2E module.
  DACT uses dual-aspect N^2 attention with cyclic PE. N2S replaced it with lighter
  "synthesis attention" for pickup-and-delivery. NeuOpt adds flexible k-opt and guided
  infeasible-region exploration. All evaluated mainly at N <= 200.
- **NICO (2026).** Learned 2-opt with edge tokens, scale-free features and the exact move
  gain added to the logit. Trained at N <= 100, it generalises to TSP1000 and beats
  classical controls on CVRP. The paper argues size generalisation depends on whether
  move-value information reaches the policy in a size-independent form.
- **LRBS (2024).** Beam search over improvement-policy rollouts with a limited rollout
  horizon. It extends pretrained improvement policies to instances 10x the training size,
  and supports online/offline adaptation. The paper reduces rollouts (n_s = 10) to save
  memory on pickup-and-delivery variants.
- **NDS (TMLR 2025).** Neural deconstruction plus greedy insertion, wrapped in batched
  simulated annealing over GPU augmentations; CVRP, VRPTW and PCVRP. Its own cost grows
  slowly: 1000 customers need 61% more runtime and 23% more memory than 100. Its baseline
  runs show where other methods hit memory limits: BQ beam search at 2000 customers works
  with beam 16 but runs out of memory at beam 64; UDC needed sample size 30 to train at
  1000 and could not be trained at 2000; NeuOpt training at larger sizes was impractical.
- **LSSL (NeurIPS 2026).** A closed loop: a sparse-graph heatmap guides a classical search
  backend, and the backend's state is fed back to recondition the model and supervise
  training. Reported to CVRP10K and TSP100K. No preprint; details are from the NeurIPS
  page and slides only.
- **UNiCS (ECAI 2025).** One sparse neural guidance module drives both local search and a
  population search and decides when to switch. TSP 10K to 71K.
- **RL-AVNS for VRP with multiple time windows (2025).** RL operator selection inside
  adaptive VNS. This is close to COAgents' move-selection agent, but small N.
- **Node-Destroyer LNS (2025).** A GNN selects nodes to remove inside existing
  metaheuristics. Training uses the full graph at N = 100 and a k = 25 sparse graph at
  N = 1000. For very large instances it only scores the 1000 customers nearest the depot.
  Up to 30K customers; 2 GB GPU memory in training.

### 4.6 Engineering-level memory savings

| Technique | Evidence in routing papers | General reference |
|---|---|---|
| Fused/IO-aware attention kernels (no materialised N^2 score matrix) | LRM-1B uses FlashAttention + BF16 + Liger kernels for a 1B-parameter routing model; ECO notes FlashAttention fixes constants but not the quadratic interaction | FlashAttention-2 (Dao 2023). PyTorch `scaled_dot_product_attention` exposes such kernels; custom masks or score MLPs, like DACT's two-aspect mixing and the jump decoder's MLP over scores, may prevent using them. |
| Activation (gradient) checkpointing | — | Chen et al. 2016: O(sqrt(L)) activation memory for one extra forward pass |
| Reversible residual layers | Pointerformer (multi-pointer transformer with reversible residuals for TSP); LocalEscaper's survey credits a reversible POMO variant with reaching TSP500 | — |
| Mixed precision, memory-light optimisers | LRM-1B: BF16 and Adafactor | — |
| Batch size scaled down with N | LRM-1B shrinks batch size as N grows beyond 125; L2R uses different batch sizes per problem (180 TSP, 60 CVRP, 128 CVRPTW) | — |
| Truncated backprop through recursion | TinyRecursiveCO: "training memory is constrained to one cycle" while effective depth is many cycles | — |
| Shared static embeddings across rollouts | ReLD: light-decoder solvers share node embeddings across POMO trajectories to cut memory | — |

---

## 5. Per-paper catalogue

Legend: Type C = construction, I = improvement / learning to search, D = decomposition,
H = heatmap, M = memory/history, G = generic. Axis = which COAgents term the technique
maps to (a within-solution, b N x N output, c across-solution, e engineering).
Max N = largest instance size the paper reports results on, as stated in its
abstract or results.

| Paper | Year, venue | Type | Memory or scaling technique | Axis | Max N reported | Time windows? | Depth |
|---|---|---|---|---|---|---|---|
| LEHD | 2023, NeurIPS | C | Light encoder, heavy decoder re-encodes remaining nodes; supervised because RL was too memory-heavy | a | 1000 | no | [P] |
| BQ-NCO | 2023, NeurIPS | C | Bisimulation state reduction; 250-NN subgraph at test; PerceiverIO linear-attention variant | a | 1000 | no | [P] |
| SIL | 2025, ICLR | C | Representative-node linear attention; self-improved training on large N | a | 100K | no | [M] |
| INViT | 2024, ICML | C | Nested kNN views, invariant normalisation | a | large (≥1K) | no | [P] |
| ELG | 2024, IJCAI | C | Global model + transferable kNN local policy | a | large (≥1K) | no | [A] |
| ICAM | 2026, IEEE T-ITS | C | Attention-free AAFM (AFT-based); scale-conditioned bias | a | large (≥1K) | no | [P] |
| DAR | 2024, arXiv | C | Distance-aware attention reshaping | a | large (≥1K) | no | [A] |
| ESF / DS decoder | 2024, Neural Networks | C | Entropy-based attention scaling; reports OOM beyond 500 in few-shot setting | a | ~1K | no | [P] |
| ReLD | 2025, ICLR | C | Light decoder made richer; shared static embeddings across rollouts save memory | a, e | large | no | [P] |
| L2R | 2025, KDD 2026 | C | Learned dynamic search-space reduction (static + learned candidate pruning) | a, b | 10M | CVRPTW to 10K | [P] |
| GELD | 2025, arXiv | C | Region-average linear attention O(nh), light global encoder + heavy local decoder | a | 744,710 | no | [M] |
| SEAFormer | 2026, arXiv | C | Clustered proximity attention O(n) with diverse polar partitions; edge-aware residual module | a | 1000+ | yes | [M] |
| CARM | 2026, arXiv | C | Constraint-aware residual modulation of decoder state; notes heavy-decoder memory | a | 1000 | yes (multi-task) | [P] |
| Decoder Scaling | 2026, arXiv | C | Depth vs width scaling of decoders, 1M to 150M params | a | — | no | [A] |
| ECO | 2026, arXiv | C | Mamba encoder, S4-style decoder; DPO training | a, e | large | no | [P] |
| Recurrent State Encoders | 2025, ECML PKDD 2026 | C | Reuse previous-step embeddings, 3x fewer layers | a | — | no | [A] |
| Pointerformer | 2023, AAAI | C | Reversible residual layers, multi-pointer decoder | e | 500 | no | [P] |
| GOAL | 2025, ICLR | C | Generalist backbone with mixed-attention adapters | — | multi-task | yes | [A] |
| RouteFinder | 2025, TMLR | C | Multi-variant foundation model | — | — | yes | [A] |
| LRM-1B | 2025, arXiv | C | 1B parameters; FlashAttention, BF16, Adafactor, batch shrinks with N | e | large | yes | [P] |
| TTPL | 2025, NeurIPS | C | Test-time projection of large instances toward training distribution | — | 100K | no | [A] |
| EFormer | 2025, arXiv | C | Edge-only input, kNN-sparsified graph encoder | a | large | no | [P] |
| Routing PE | 2026, arXiv | C | Geometry-grounded hierarchical PE | a | — | several variants | [A] |
| GLOP | 2024, AAAI | D | Global partition heatmap + local construction | b, D | 100K | no | [A] |
| UDC | 2024, NeurIPS | D | kNN sparse graph + AGNN dividing policy + small conquering solver | b, D | 10K | no | [P] |
| H-TSP | 2023, AAAI | D | Hierarchical upper/lower policies | D | 10K | no | [A] |
| L2Seg | 2025, arXiv | I, D | Learn which segments are stable; aggregate them into hypernodes | D | 10K (CVRPLib XXL) | yes | [M] |
| DualOpt | 2025, AAAI | D | Grid divide-and-conquer, then path-based divide-and-optimise; partial routes reduced to endpoints | D | large TSP | no | [P] |
| LocalEscaper | 2025, arXiv | I, D | Regional reconstruction; lightweight kNN-based network | a, D | 100K | no | [P] |
| OD-Gear | 2026, arXiv | C, D | Distils HGS + clustering into a kNN-GAT, O(kN) | a, D | 10K | no | [P] |
| HyperNS | 2025, Front. Comput. Sci. | H, D | Sparse heatmap via sampled subgraphs; supernodes; hyper tour | b, D | large TSP | no | [P] |
| L2D | 2021, NeurIPS | I, D | Learned subproblem selection for a classical sub-solver | D | 3000 | no | [A] |
| Revisiting L2D | 2026, arXiv | I, D | Automatically designed subproblem heuristics replace the network | D | large CVRP | no | [P] |
| DACT | 2021, NeurIPS | I | Dual-aspect attention + cyclic PE (COAgents' E2E module) | a | ~200 | no | [A] |
| N2S | 2022, IJCAI | I | Synthesis attention (lighter than DACT) for PDP | a | ~200 | no | [A] |
| NeuOpt | 2023, NeurIPS | I | Flexible k-opt; guided infeasible-region exploration | a | ~200 | no | [A] |
| DRHG | 2025, AAAI | I | Hyper-graph reduction of intact edges + representative-node linear attention | a, b, D | 10K | no | [M] |
| NDS | 2025, TMLR | I | Neural deconstruction + greedy insertion; batched GPU search | b | 2000 | yes (VRPTW, PCVRP) | [M] |
| LRBS | 2024, arXiv | I | Limited-rollout beam search over an improvement policy | — | 10x training size | PDTSP variants | [M] |
| NICO | 2026, arXiv | I | Edge tokens, no PE, scale-free features, exact gain in logit | a | 1000 | no | [M] |
| Node-Destroyer LNS | 2025, arXiv | I | GNN node removal; kNN sparse graph at larger N; nearest-1000 window | a | 30K | no | [P] |
| RL-AVNS (multi-TW) | 2025, arXiv | I | RL operator selection in adaptive VNS | — | small | yes (multiple) | [A] |
| UNiCS | 2025, ECAI | I, H | Sparse graph network guiding LS and population search | b | 71,009 | no | [P] |
| LSSL | 2026, NeurIPS | I, H | Closed loop: sparse-graph heatmap guides a classical backend, backend state reconditions the model | b | 10K CVRP / 100K TSP | no | [A] |
| MARCO | 2024, IJCAI | M | Shared memory of visited solutions; similarity retrieval | c | 1200 | no | [M] |
| MEMENTO | 2025, NeurIPS | M | Per-node retrieval of past transitions; MLP logit correction | c | — | no (CVRP yes) | [M] |
| MIStar | 2025, NeurIPS | M, I | Compact incidence-matrix memory; top-K similarity; revisit penalty | c | — | n/a (FJSP) | [M] |
| Moco | 2024, arXiv | M | Learned meta-optimizer over search statistics; kNN-sparsified graphs | c, a | 500 | no | [P] |
| Lischka et al. | 2024, arXiv | G | kNN and 1-tree sparsification and attention masks | a, b | — | no | [P] |
| SoftDist | 2024, ICML | H | Distance-softmax heatmap baseline; critique of learned heatmaps | b | 10K | no | [P] |
| DIFUSCO | 2023, NeurIPS | H | Diffusion over sparse kNN edge graphs | b | 10K | no | [A] |
| Fast T2T | 2024, NeurIPS | H | Consistency-model heatmaps, fewer denoising steps | b | 10K | no | [A] |
| DeepACO | 2023, NeurIPS | H | Sparse kNN heatmap for ACO | b | large | no | [A] |
| TinyRecursiveCO | 2026, arXiv | H | Tiny recursive model; backprop through one cycle only | e | 10K | no | [P] |
| FlashAttention-2 | 2023 | G | IO-aware exact attention, no N^2 score storage | e | — | — | [A] |
| Gradient checkpointing | 2016 | G | Recompute activations; sublinear memory | e | — | — | [A] |
| Exphormer | 2023, ICML | G | Sparse graph attention with expander edges + virtual nodes | c | — | — | [A] |
| SGFormer | 2023, NeurIPS | G | Single-layer linear global attention for large graphs | c | — | — | [A] |
| Polynormer | 2024, ICLR | G | Linear-time polynomial-expressive graph transformer | c | — | — | [A] |
| NCO-VRP survey | 2024, TNNLS submission | — | Taxonomy reference | — | — | — | [A] |

---

## 6. Where COAgents stands

- **Category.** COAgents is a learning-to-search hyper-heuristic. A learned controller
  chooses solution, operator and restart over a classical local-search engine. Its nearest
  neighbours are L2D/L2Seg (learned guidance of a classical engine), NDS/DRHG (learned
  destroy and repair), NeuOpt/NICO (learned move selection), and MARCO/MIStar (learned use
  of search history). Its distinctive pieces are the explicit partial search graph and the
  learned whole-solution "jump". No paper found combines node selection, move selection
  and learned restarts over an explicit history graph, so the conceptual position still
  holds.
- **Scale.** COAgents reports results up to N = 100. The comparison set in the paper
  (POMO, MVMoE, DACT, NeuOpt, NCE) is from 2020 to 2024. The construction and
  decomposition families now routinely report 1K to 100K. The improvement and
  learning-to-search family is slower but has reached 1K to 10K (NICO, NDS, DRHG, L2Seg,
  LSSL, UNiCS, Node-Destroyer). On VRPTW specifically, large-N neural results are few
  (SEAFormer, L2Seg, L2R CVRPTW, CARM), so time windows at 1K would still sit in a thin
  part of the field.
- **Architecture age.** The E2E module is DACT (2021): dense dual-aspect N^2 attention,
  cyclic positional encodings, and an N x N score head. The same group's later models (N2S,
  NeuOpt) lightened the attention. 2025 to 2026 improvement-policy work (NICO) argues that
  positional encodings over node tokens are what blocks size transfer.
- **History representation.** Memory-augmented peers compress each visited solution to a
  fixed-size record and retrieve top-k similar ones. COAgents keeps a full N-row feature
  matrix per visited solution and, in the current code, attends densely across all of
  them. That is the main structural difference on axis (c).
- **Where the memory actually goes** (Section 2). The paper presents the jump decoder as
  the only N-dependent term, run on one solution. In the code, the jump model's DACT
  encoder and decoder both run on every solution in the history, and only one output row
  is used. The PSG attention is dense-then-masked across basins with a 96-solution cap,
  not 64. These code-level settings may explain more of the observed memory growth than
  the architecture itself; peak memory has not been measured yet.
- **Training signal.** COAgents is supervised against HGS-derived targets at N = 100.
  Several scaled methods remove the need for large-N labels: self-improvement (SIL,
  LocalEscaper's weak supervision), RL with sparse candidates (NDS, NICO), test-time
  projection (TTPL), or closing the loop with the search backend (LSSL). This matters if
  COAgents is ever trained above N = 100.

## 7. Open questions for the synthesis step

1. What are S and peak GPU memory in real runs? Section 2 shows that `E2ENet` receives
   all basins and `HeuristicNet` receives PSG2, but the purged path lengths, and so S, are
   unmeasured.
2. Both networks import the dense-masked `MaskedBlockTransformer`; the sparse
   `BlockTransformer` import is commented out in `model/layerE2E.py:8`. Were the released
   checkpoints trained with the same layer, so that swapping attention implementations
   needs retraining or only a numerically equivalent rewrite?
3. Which COAgents moves (the 19 low-level heuristics) change only a local segment? That
   decides how much L2Seg/DRHG-style aggregation of unchanged segments could apply.
4. For VRPTW, which candidate definition replaces spatial kNN (time-window-compatible
   neighbours, as in the granular neighbourhoods classical solvers use)? No paper here
   gives a learned answer at scale; SEAFormer's polar clusters and L2R's learned
   reduction are the closest.
5. Can the jump agent output a sparse or partial structure (a destroy set, or scores on a
   kNN candidate graph) instead of a full N x N matrix without losing the ablation gain
   reported in Table 3 of the paper (gap 3.7% vs 7.8% without the jump agent)?
