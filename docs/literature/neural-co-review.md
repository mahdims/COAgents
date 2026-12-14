# Learned solvers for combinatorial optimization: where the field stands (December 2026)

This review maps the academic work on neural and learned solvers for combinatorial
optimization (CO): constructive policies, learning to search, heatmap and diffusion
solvers, learning inside MILP solvers, multi-task and foundation models, and program
search with large language models. It extends the narrower
[large-n-memory-review.md](large-n-memory-review.md), which covers scaling and
attention memory for routing.

Every paper named here is in the index, [papers.md](papers.md) (generated from
[papers.csv](papers.csv)), with its venue, problem tags, paper link, code link and the
name of its local PDF. Search the CSV with `grep -i <keyword>` or filter on the
`family` column; the family codes are used in the section headings below.

## 1. Method and depth of reading

**Collection.** Candidates came from four sources:

- Semantic Scholar bulk search, 24 queries sorted by citation count (2017 onwards);
- the community-maintained ML4CO paper list (Thinklab-SJTU `awesome-ml4co`), filtered
  to 2023-2026 papers at NeurIPS, ICML, ICLR, AAAI, IJCAI, KDD, TMLR, AISTATS and OR
  journals;
- the arXiv API and a few targeted web searches for 2025-2026 work and benchmarks;
- the 60 papers of the earlier large-N review.

**Selection.** Kept: landmark papers (high citation counts), papers at the venues
above, the independent evaluations and benchmarks, and a targeted pass over learned
operator selection, learned LNS and hyper-heuristics. Dropped: off-topic entries,
duplicates, and application papers in non-CO venues. The index holds 270 papers: 56
constructive, 36 MILP, 28 learning-to-search, 26 multi-task and generalization, 21
sampling and unsupervised, 20 heatmap, 16 LLM program search, 17 evaluations and
benchmarks, and smaller groups. (These counts are as of this review; 16 papers were added later for
[sota-and-benchmarks.md](sota-and-benchmarks.md).)

**Verification.**

- Each local PDF was checked by matching the index title against the first page of
  the extracted text.
- Each code link was checked to exist on GitHub. Links come from the community list
  or from the paper body. Links that point to a baseline's repository were removed.
- 18 papers have no local copy; most are OpenReview-only, and OpenReview refuses
  scripted downloads. The index marks them `none` and links the venue page or a
  Semantic Scholar record.
- Years are the year of the venue, not of the first preprint.

**Depth.** The `read` column of the index records the depth per paper. Counts:

- 209 papers were read at abstract level;
- 2 were read for findings and conclusions: FrontierCO and the 2026 routing survey;
- 17 are known by title and venue only, because they have no PDF or no usable
  extracted abstract;
- 42 come from the large-N review, which gives its own depth tags.

Section 4 relies on the full abstracts of the evaluation papers plus the findings of
the two papers above. Statements in the form "X beats Y" are the authors' own claims
unless Section 4 is cited. Where a claim depends on the compute budget, the text says
so.

## 2. Short answer

1. **On standard synthetic benchmarks, authors report learned solvers close to the
   best classical heuristics for small and medium instances.** Three examples:
   - LEHD (NeurIPS 2023) reports near-optimal solutions for uniform TSP and CVRP up
     to 1,000 nodes. FrontierCO quotes its gap as 0.72% on the standard TSP test
     set.
   - NDS (TMLR 2025) reports beating SISRs and HGS on its CVRP benchmarks at
     similar wall-clock time.
   - NeuOpt (NeurIPS 2023) notes that neural solvers have closed the gap to, or
     surpassed, some hand-crafted solvers.

   These are authors' results on uniform random instances drawn from the training
   distribution.
2. **Independent evaluations do not support "neural solvers beat classical solvers"
   in general.** On real-world structure, distribution shift and very large
   instances, every independent study read here finds learned solvers behind the
   best classical solvers, sometimes far behind.
   - FrontierCO (ICLR 2026) finds that LEHD's 0.72% gap on the standard TSP set
     becomes 10% on its easy set and 77% on its hard set. It also reports
     out-of-memory failures on 4 of 8 problems.
   - The 2026 neural routing survey finds that models trained on uniform data can
     lose to nearest-neighbour and random-insertion heuristics on diverse benchmark
     instances.
   - Older audits reach the same conclusion: Liu et al. 2023 on TSP, Böther et al.
     2022 on MIS tree search, and Angelini & Ricci-Tersenghi 2023 on
     physics-inspired GNNs.
3. **The search procedure often carries more weight than the learned part.**
   - For heatmap + MCTS on TSP, two independent studies find that a simple
     non-learned heatmap matches or beats the learned ones. Xia et al. (ICML 2024)
     use a distance-based heatmap; Pan et al. (ICLR 2026) use a parameter-free
     k-nearest-neighbour heatmap with a well-tuned MCTS.
   - For MIS, the GCN in the guided tree search of Li et al. 2018 can be replaced
     by random values; the search relies on graph kernelization instead (Böther et
     al. 2022).
4. **Hybrids with strong classical solvers are where learned components most
   reliably add value.**
   - The learned component guides a solver that is already state-of-the-art: edge
     candidates for LKH (NeuroLKH), branching and cut selection in MILP solvers,
     which solution segments to freeze in an iterative solver (L2Seg, 2x to 7x
     speed-ups reported), or operators written into HGS (RFTHGS).
   - The ML4CO competition (NeurIPS 2021) and the MILP literature have worked this
     way from the start.
5. **The visible 2025-2026 trends:**
   - multi-task and "foundation" routing models (MVMoE, RouteFinder, CaDA, SHIELD,
     MTL-KD, GOAL, UniCO);
   - real-world routing with asymmetric costs and hard constraints (RRNCO, RADAR,
     PIP, constraint-tightness studies);
   - self-improvement and preference-based training instead of plain REINFORCE (SIL,
     Gumbeldore, MACSIM, BOPO, PO);
   - test-time scaling for diffusion solvers (Fast T2T, COExpander, NEXCO,
     generation as a search operator);
   - large language models writing heuristics as programs (FunSearch, EoH, ReEvo,
     MCTS-AHD, AlphaEvolve).

   FrontierCO finds the LLM-designed solvers competitive with HGS and KaMIS on some
   hard sets, but with high variance.
6. **Evaluation practice is now a research topic of its own**, with benchmarks that
   aim to fix the "train and test on the same synthetic distribution" protocol:
   FrontierCO, ML4CO-Bench-101, CO-Bench, Distributional MIPLIB, RL4CO, ML4TSPBench,
   and the routing survey's generalization pipeline.

## 3. The field by method family

### 3.1 Constructive policies and their training (`AR`)

**Lineage.**

- Pointer Networks (Vinyals et al. 2015) and Bello et al. 2017 introduced
  sequence-to-sequence construction.
- Nazari et al. 2018 and Kool et al.'s Attention Model (ICLR 2019) set the
  encoder-decoder template for routing.
- POMO (Kwon et al. NeurIPS 2020) added multiple rollouts from symmetric starts with a
  shared baseline; it remains the default training scheme.

**Refinements to POMO.**

- Symmetry: Sym-NCO.
- Matrix inputs for asymmetric costs: MatNet.
- Multiple decoders: MDAM.
- Populations and diversity: Poppy, PolyNet.

**Three directions dominate 2023-2026.**

1. **Heavy decoders, light encoders.** These are the models that generalize from 100
   to 1,000+ nodes: LEHD, BQ-NCO, then ReLD, ICAM, INViT and ELG. The large-N review
   covers them in detail.
2. **Training without plain policy gradient.**
   - Self-improvement: the model imitates its own best samples (SIL; Gumbeldore by
     Pirnay & Grimm, TMLR 2024; MACSIM, ICLR 2026).
   - Preference optimization: BOPO and PO, ICML 2025.
   - Self-labelling for job-shop scheduling (Corsini et al. NeurIPS 2024).
3. **Richer decoding actions.**
   - Insertion instead of appending (Learning to Insert, NeurIPS 2025).
   - Parallel multi-agent decoding (PARCO, NeurIPS 2025).
   - Explicit one-step consequence features (LINC, NeurIPS 2026).

**Scheduling.** Constructive dispatching policies over disjunctive graphs lead here.
L2D (Zhang et al. NeurIPS 2020) is the most cited; later work includes the improvement
method L2S (ICLR 2024), self-labelling, ReSched (ICLR 2026) and multi-objective FJSP
(ICLR 2026).

### 3.2 Test-time search, adaptation and memory (`TTS`)

Sampling and greedy rollouts plateau quickly, so a line of work spends inference
compute on search:

- **Weight adaptation:** Efficient Active Search (EAS; Hottung et al. ICLR 2022)
  fine-tunes a subset of weights per instance.
- **Search over rollouts:** Simulation-guided Beam Search (SGBS; Choo et al.
  NeurIPS 2022) uses POMO rollouts to score beam candidates.
- **Latent-space search:** COMPASS (NeurIPS 2023).
- **Meta-learned adaptation schedules:** Meta-SAGE (ICML 2023).
- **Memory of past search, so sampling avoids repeats:** MARCO (IJCAI 2024) and
  MEMENTO (NeurIPS 2025).
- **Robustness:** ROCO (ICLR 2023) attacks solvers with perturbed instances. The
  Collaborative Neural Framework (NeurIPS 2024) defends against such perturbations
  with ensembles.

These papers report that adding test-time search to a constructive model closes
much of its remaining gap on in-distribution instances. The cost is runtime that is
no longer "milliseconds per instance".

### 3.3 Heatmaps, non-autoregressive prediction and search (`NAR`)

These methods predict an edge or node score matrix once, then decode it with search.

- **Lineage:** Joshi et al. 2019 (GCN + beam search) and Fu et al. AAAI 2021
  (Att-GCN + MCTS), then DIMES (meta-learned heatmap, NeurIPS 2022), UTSP
  (unsupervised, NeurIPS 2023) and DIFUSCO (graph diffusion, Sun & Yang NeurIPS 2023).
  DIFUSCO started the diffusion line.
- **Diffusion line:** T2T and Fast T2T (gradient search at test time, consistency
  models), COExpander (ICML 2025), StruDiCO and generation-as-search-operator
  (NeurIPS 2025), NEXCO (ICLR 2026). These works spend more test-time compute on
  generation and search rather than on a single denoising pass.
- **Heatmap-guided metaheuristics:** DeepACO (NeurIPS 2023) and GFACS (AISTATS 2024)
  feed a learned heatmap into ant colony optimization.
- **Critique:** two papers dispute how much the learned heatmap contributes; see
  Section 4. A related observation from the large-N review: these methods usually
  sparsify to a kNN graph, so the "learned" signal sits on top of a strong
  geometric prior.

### 3.4 Unsupervised, sampling and physics-inspired solvers (`SAMP`)

These methods mostly target graph problems (MIS, max-cut, max-clique, vertex cover).

- **Relaxation losses:**
  - Erdős Goes Neural (NeurIPS 2020) trains a GNN on a probabilistic relaxation with
    a guarantee on the expected cost.
  - PI-GNN (Schuetz et al. Nature MI 2022) optimizes a QUBO relaxation per instance.
    Angelini & Ricci-Tersenghi (Nature MI 2023) showed that a near-linear greedy
    algorithm beats it on MIS.
- **Sampling-based:**
  - iSCO (Sun et al. ICML 2023) is a GPU-parallel discrete Langevin sampler that
    beats several learned solvers without training.
  - Later work on discrete Langevin dynamics: Regularized LD (ICML 2025), fractional
    LD (NeurIPS 2025), NLD4CO (NeurIPS 2026).
  - Diffusion samplers: DiffUCO (ICML 2024), SDDS (ICLR 2025).
  - GFlowNets: Zhang et al. NeurIPS 2023.
  - Heat diffusion: NeurIPS 2024.
- **Benchmark:** Böther et al. (ICLR 2022) is the standard MIS benchmark; it showed
  that classical solvers (KaMIS) are usually faster at similar quality.

### 3.5 Learning to search: improvement, LNS and learned operators (`IMP`)

This family is closest to COAgents: a policy acts inside an iterative search over
complete solutions.

- **Learned local moves.**
  - NeuRewriter (Chen & Tian NeurIPS 2019) learns region and rule selection.
  - Wu et al. (TNNLS 2021) and da Costa et al. (ACML 2020) learn 2-opt and swap
    pair selection.
  - DACT (NeurIPS 2021, dual-aspect collaborative attention with cyclic positional
    encoding) and N2S (IJCAI 2022) are the Transformer improvement models.
  - NeuOpt (NeurIPS 2023) learns flexible k-opt and explores infeasible regions with
    a guided penalty.
- **Learned destroy and repair.**
  - NLNS (Hottung & Tierney ECAI 2020).
  - L2I (Lu et al. ICLR 2020) selects improvement and perturbation operators for
    CVRP with RL.
  - LRBS and NDS (2024-2025) learn ruin and rebuild. NDS reports beating HGS and
    SISRs at matched wall-clock time on its CVRP sets.
  - DRHG (AAAI 2025) uses hypergraphs for destroy-and-repair.
  - Graph-based learned LNS for integer programs: Song et al. NeurIPS 2020, Wu et al.
    NeurIPS 2021, Sonnerat et al. 2021, CL-LNS (ICML 2023). These sit in the MILP
    family's neighbourhood.
- **Learned control of a classical search.**
  - DR-ALNS (Reijnen et al. 2022) picks ALNS operators and parameters online.
  - The deep-RL hyper-heuristic of Zhang, Bai & Qu (EJOR 2022) selects low-level
    heuristics.
  - NeuroLS (ECML-PKDD 2022) controls the acceptance and perturbation of local
    search.
- **Guidance of a strong solver.**
  - Edge candidates for LKH: NeuroLKH (NeurIPS 2021) and VSR-LKH (AAAI 2021).
  - GNN-guided local search with a regret heatmap (Hudson et al. ICLR 2022).
  - L2Seg (ICLR 2026) learns which solution segments to freeze; the authors report
    2x to 7x speed-ups for classical, learned and hybrid iterative solvers.
  - RFTHGS (ICLR 2026) fine-tunes a small language model to write HGS crossover
    operators.
- **Search with memory or closed loops.** MARCO and MEMENTO; LSSL (NeurIPS 2026), a
  closed loop where search results retrain the model, covered in the large-N
  review.

**What the evidence says.** The 2026 routing survey benchmarks improvement-based and
constructive routing solvers under one pipeline and makes two points:

- Within the same algorithmic framework, the learned rules beat their handcrafted
  counterparts.
- The frameworks of current improvement-based neural solvers are simpler than those
  of advanced heuristics such as HGS, which by itself may limit their final quality.

The strongest results in this section come from methods that guide a state-of-the-art
algorithm rather than replace it: NeuroLKH, L2Seg and RFTHGS. NDS is the exception,
an end-to-end learned ruin-and-rebuild method reporting HGS-level results.

### 3.6 Decomposition and large-scale solving (`DEC`)

Large instances (10k to 100k+ nodes) are handled almost entirely by decomposition:

- Learning to Delegate (Li et al. NeurIPS 2021) and Select-and-Optimize (AISTATS
  2023) pick subproblems for a sub-solver.
- H-TSP (AAAI 2023) and GLOP (AAAI 2024) are hierarchical partition-then-construct
  methods.
- UDC (NeurIPS 2024) is a unified divide-and-conquer framework.
- SIL (ICLR 2025) and L2R (KDD 2026) use local kNN candidate sets with heavy decoders. L2R reports
  beating HGS on CVRP 50k and 100k with greedy decoding and a large speed-up.

Details and memory trade-offs are in the large-N review. FrontierCO is a sobering
check here: at 10M nodes, autoregressive solvers cannot return a solution within an
hour, and "neural is fast" stops holding without reduction techniques.

### 3.7 Generalization, multi-task and foundation models, real-world routing (`MT`)

**Multi-task routing.** One model for many VRP variants (capacity, time windows,
backhauls, open routes, duration limits):

- MTPOMO (KDD 2024), MVMoE (ICML 2024), RouteFinder (TMLR 2025).
- CaDA, SHIELD and the mixed-curvature pretraining paper (ICML 2025).
- MTL-KD and state-decomposable mixtures of experts (NeurIPS 2025).
- Chain-of-Context and Combination-of-Experts (ICLR 2026).

**Cross-problem models.**

- GOAL (ICLR 2025): a generalist backbone with problem-specific adapters.
- UniCO (ICLR 2025): reduces problems to general TSP.
- OPTFM (NeurIPS 2025): multi-view graph transformer pretraining.
- ConRep4CO (ICLR 2026): contrastive instance representations.
- MILP foundation models on generated instances (Li et al. ICLR 2025, MILP-Evolve).

**Generalization and robustness.**

- Joshi et al. (Constraints 2022) show that TSP models trained at one size
  generalize poorly.
- Omni-generalizable VRP (ICML 2023), test-time projection learning (NeurIPS 2025)
  and Wasserstein coresets (ICLR 2025) address distribution and size shift.
- Luo et al. (NeurIPS 2025) show that CVRP models overfit the capacity tightness
  they were trained on.

**Real-world features.**

- Asymmetric cost matrices from road networks: RRNCO, RADAR (ICLR 2026).
- Hard constraints where masking itself is intractable: PIP (NeurIPS 2024), and the
  ICLR 2026 paper on efficient constraint handling.
- Robust routing under uncertain travel times (NeurIPS 2024).
- Time-dependent TSP (NeurIPS 2025).
- Multigraphs (ICLR 2026).

This is the most active routing sub-area in 2025-2026 by paper count.

### 3.8 Multi-objective CO (`MO`)

- Decomposition with a conditioned model: PMOCO (ICLR 2022, Pareto set learning).
- Meta-learning: EMNH (NeurIPS 2023).
- Diversity enhancement: NHDE (NeurIPS 2023).
- Better weight embeddings: WE (ICLR 2025).
- Image + graph fusion: GIMF (ICLR 2025).
- Multi-objective FJSP (ICLR 2026).
- MEoH (AAAI 2025) applies LLM program search to the same goal.

### 3.9 Learning inside MILP solvers (`MILP`)

This is the most mature and most "OR-accepted" family. The learned component makes a
decision inside branch-and-bound, so the solver's exactness is preserved.

- **Node selection.** He et al. NeurIPS 2014 learn the node search order by
  imitation.
- **Branching.**
  - Learning to branch: Balcan et al. ICML 2018.
  - GCNN imitation of strong branching: Gasse et al. NeurIPS 2019, the most
    influential paper here.
  - Hybrid CPU models: Gupta et al. NeurIPS 2020.
  - Symbolic branching policies: Kuang et al. ICML 2024.
  - An MDP view of variable selection: NeurIPS 2025.
- **Cutting planes.**
  - Tang et al. ICML 2020, Huang et al. 2021.
  - Lookahead imitation: Paulus et al. ICML 2022.
  - Hierarchical sequence models: Wang et al. ICLR 2023.
  - Separator configuration: Li et al. NeurIPS 2023; Ye et al. NeurIPS 2025.
  - Cut-generating functions: Cheng & Basu NeurIPS 2024.
- **Primal heuristics.**
  - Neural Diving: Nair et al. 2020.
  - Predict-and-search: Han et al. ICLR 2023; ConPaS, ICML 2024.
  - GNN-and-GBDT-guided LNS: ICML 2023.
  - LLM-designed LNS neighbourhoods: ICML 2025.
  - Learned diving: Paulus & Krause NeurIPS 2023.
- **Theory.**
  - GNN expressiveness for MILP: Chen et al. ICLR 2023.
  - Capacity to represent strong branching: NeurIPS 2024.
  - Symmetry and orbit features: ICLR 2025.
  - Generalization bounds for learned branch-and-cut policies: NeurIPS 2025.
- **Data.** ML4CO competition (NeurIPS 2021), Distributional MIPLIB (2024), and
  instance generators (G2MILP, MILP-StuDio, MILP-Evolve).
- **Survey.** Scavuzzo et al. (Mathematical Programming 2024) is the authoritative
  survey.

**What the evidence says.** Reported gains are largest within a homogeneous
instance distribution, which is the standard training setup. Most papers compare
against SCIP rather than commercial solvers, and transfer to heterogeneous libraries
such as MIPLIB is less studied; Distributional MIPLIB was built to address this.

### 3.10 LLM-driven algorithm design and LLM solvers (`LLM`)

Since 2024 this is the fastest-growing family.

**Program search.** An LLM writes code for a heuristic or a component, and an
evolutionary or tree-search loop keeps the best programs.

- FunSearch (Romera-Paredes et al. Nature 2024) introduced the loop on bin packing
  and cap-set problems.
- EoH (ICML 2024), ReEvo (NeurIPS 2024), HSEvo (AAAI 2025), MCTS-AHD (ICML 2025),
  EoH-S (AAAI 2026) and meta-optimized heuristic generation (ICLR 2026) refine the
  search over programs.
- AlphaEvolve (2025) scales the loop.
- EvoTune (2025) and RFTHGS (ICLR 2026) fine-tune the model during the search.
- Platforms: LLM4AD.
- Benchmarks: CO-Bench (36 problems).
- Survey: Liu et al., ACM Computing Surveys.

**LLMs as solvers or modellers.**

- OPRO (ICLR 2024) optimizes through prompting.
- End-to-end LLM solvers (NeurIPS 2025).
- Agentic VRP solving (ICLR 2026).
- ViTSP (ICLR 2026) uses a vision-language model to pick subregions of large TSPs.
- OptiMUS (ICML 2024) formulates MILP models from text.

**What the evidence says.** FrontierCO is the first broad independent comparison.
LLM-designed solvers sometimes beat the best human solvers: FunSearch over HGS on its
hard CVRP set, Self-Refine over KaMIS on its easy MIS set. They also show high
variance across problems and runs. The winning programs were sophisticated classical
algorithms, such as iterated local search with regret insertion and VND, or
kernelization plus exact solving. In other words, the gain came from automating
heuristic engineering, not from a new solving paradigm.

## 4. Independent evaluations: what they found

These studies test other groups' methods under common protocols. They are the best
evidence for "where the field stands", and they agree with each other.

| Study | Scope | Main finding |
|---|---|---|
| Liu et al. 2023 (IEEE CIM) | NCO vs classical solvers on TSP: effectiveness, efficiency, stability, scalability, generalization | Neural solvers fall short in nearly all aspects; possible advantage only in time and energy on small instances with ample training data |
| Böther et al. 2022 (ICLR) | MIS: guided tree search and other learned solvers vs KaMIS | The GCN in Li et al.'s tree search can be replaced by random values; results not reproducible; classical solvers often faster at similar quality |
| Angelini & Ricci-Tersenghi 2023 (Nature MI) | PI-GNN on MIS and max-cut | A near-linear greedy algorithm finds much better MIS solutions than the GNN |
| Xia et al. 2024 (ICML, position) | Heatmap + MCTS for large TSP | A simple non-learned heatmap beats learned heatmaps; the paradigm is inferior to LKH-3 |
| Pan et al. 2026 (ICLR) "Beyond the Heatmap" | Component study of heatmap + MCTS TSP solvers | MCTS configuration dominates; a parameter-free kNN heatmap with tuned MCTS matches or beats learned heatmaps |
| ML4CO-Bench-101 (NeurIPS 2025) | 65 datasets, 7 graph problems, unified re-implementations | Pre- and post-processing tricks often hide weak learned components; benchmark reports their raw contribution |
| FrontierCO (ICLR 2026) | 8 problems, real and competition instances, up to 10M nodes; 16 ML solvers vs SOTA classical | ML solvers lag, especially on hard and large sets (LEHD: 0.72% on the standard set, 10% on easy, 77% on hard); OOM in 4 of 8 problems; LLM agents sometimes beat SOTA but with high variance |
| Survey on Neural Routing Solvers (2026) | Pretrained routing models under a generalization-focused pipeline | Models trained on uniform data can lose to nearest neighbour and random insertion; the standard pipeline gives "overly optimistic conclusions"; learned components still help within the same framework |
| Neural Solver Selection (ICML 2025) | TSP and CVRP neural solvers | Solvers are complementary per instance; selecting per instance beats any single one |
| Luo et al. 2025 (NeurIPS) | CVRP with varying capacity tightness | Existing models overfit to the trained tightness |
| Complexity scaling laws (NeurIPS 2025) | TSP models vs problem size and dimension | Suboptimality grows predictably with problem size for fixed-size models |

**Shared conclusions across these studies.**

- Reported gains depend heavily on training and testing on the same synthetic
  distribution and size.
- Classical solvers (LKH-3, HGS, KaMIS, Gurobi or SCIP) remain the reference on
  real-world and very large instances.
- Learned components add measurable value inside a fixed algorithmic framework.
- Benchmarks and evaluation protocols are now accepted as a contribution at the main
  venues.

## 5. Where the academic community stands

**Venues and volume.** The work is concentrated at NeurIPS, ICLR and ICML (177 of the
270 indexed papers). AAAI, IJCAI, KDD and TMLR follow. OR journals (EJOR, Computers &
OR, INFORMS JoC, Transportation Science, Mathematical Programming) carry the MILP
surveys, the solver baselines and a growing share of applied routing. Papers per year
in the index rise from about 20 in 2022 to about 40-70 per year in 2023-2026. The
index is selective, so these counts understate the field.

**Groups and shared code.** Much of the routing work comes from a few groups that
release code and pretrained models:

- the ai4co / KAIST community (RL4CO, RouteFinder, PARCO, RRNCO);
- the Singapore-based groups around Cao and Ma (DACT, N2S, NeuOpt, MVMoE);
- CIAM at SUSTech (LEHD, SIL, the routing survey);
- Thinklab at SJTU (T2T, ML4CO-Bench-101, UniCO, MaskCO);
- InstaDeep (Poppy, COMPASS, MEMENTO);
- Hottung and Tierney (EAS, NLNS, PolyNet, NDS);
- CityU (EoH, LLM4AD).

On the MILP side the DS4DM group at Polytechnique Montréal (Gasse, Lodi) and Google
DeepMind are central. RL4CO, LLM4AD and ML4CO-Bench-101 serve as common codebases.

**Points of consensus.**

- Pure end-to-end constructive solvers are fast and good in distribution. They are
  not competitive with state-of-the-art heuristics on large or structurally different
  instances without decomposition or search.
- Search matters, and comparisons must fix the search budget and configuration.
- Hybrids that learn a decision inside a strong classical algorithm give the most
  reliable gains: branching, cut selection, candidate edges, operator choice,
  segment freezing, written operators.
- Evaluation must include real benchmark libraries (TSPLib, CVRPLib, MIPLIB, DIMACS)
  and size and distribution shift.

**Contested or open.**

- Whether learned heatmaps carry information beyond kNN structure (Section 4).
- Whether "foundation models" for routing generalize beyond the attribute
  combinations seen in training, or mainly amortize training cost across variants.
- How much of the LLM program-search gain survives fixed compute budgets and repeated
  runs, given the variance FrontierCO reports.
- Scaling to millions of nodes without problem reduction, which FrontierCO flags as an
  open problem.

**Direction of travel.** Since 2024 the frontier has moved:

- from a single synthetic distribution to multi-task, multi-distribution and real-cost
  settings;
- from REINFORCE to self-improvement and preference objectives;
- from heatmaps to test-time scaling;
- from end-to-end policies towards learned components inside classical solvers,
  either as networks or as generated code.

## 6. Where COAgents sits in this map

This section is a factual placement only; it makes no recommendations.

**Family.** COAgents belongs to the learning-to-search family (Section 3.5), with
three features that are uncommon together:

- several cooperating policies: a Node Selection Agent, a Move Selection Agent and a
  Jump Agent;
- a partial search graph that records search history, which places it near the
  memory-augmented work (MARCO, MEMENTO, LSSL);
- an improvement backbone taken from DACT.

**Closest relatives.**

- In mechanism: DACT, N2S and NeuOpt (Transformer improvement), DR-ALNS and the
  RL hyper-heuristic (learned control of a search), and L2I (learned operator
  selection).
- In aim, learned guidance of an iterative search over complete solutions: NeuroLS,
  L2Seg and NDS.

**Evaluation context.** The evaluations in Section 4 show what reviewers now expect
from methods in this family:

- comparison with HGS or PyVRP and LKH-3 at matched wall-clock time;
- results on CVRPLib or Solomon/Gehring-Homberger instances, not only uniform random
  ones;
- size and distribution shift.

[sota-and-benchmarks.md](sota-and-benchmarks.md) sets COAgents' published numbers
beside the strongest current methods for CVRP, VRPTW and JSSP, and lists the
benchmarks the paper does not yet use.

## 7. Using the index

- `docs/literature/papers.csv` is the source and has one row per paper:
  - title, authors, year, venue;
  - `family` (codes as in Section 3) and `problems` (semicolon-separated tags);
  - arXiv id, paper URL, verified code URL, local PDF file name;
  - citation count with its source;
  - which review uses the paper.
- `docs/literature/papers.md` is generated from it by `build_index.py`.
- Local PDFs are in `docs/literature/papers/` and are not tracked in git. Each row
  links where to re-download its PDF.
- To add a paper: append a row to the CSV, put the PDF in `papers/`, and rerun
  `python docs/literature/build_index.py`.
