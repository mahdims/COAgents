# Problem adapter: interface between the search core and the problem

Status: interface spec for the E1 refactor (decision D4 in
`docs/ideas/jssp-integration-design.md`), 2026-12-13. Strictly behaviour-preserving:
seeded CVRP and VRPTW trajectories must stay identical to `main`.

## What the core does with a problem today

Read from `HyperHeuristic.py` and `historyHH.py` on `main` (4df1c864):

| Core step | Problem code it calls now |
|---|---|
| Initial solution | `Solution.savingsMethod()` |
| Warm start | `ALNSLocal` (3 seeded restarts, 8 iterations each), then replays its history into `HistoryHH` |
| Embedding a solution | `embed_sample(solution, problem_type)` returns a `Sample` (u, v, t) |
| Storing a solution | `sample.t`: a depot-padded route sequence of fixed length `NUMBER_NODES - 1 + 2 * NUMBER_VEHICLES`, checked in `HistoryHH.update` |
| Rebuilding a stored solution | `HistoryHH.get_solution`: `list_routes(t)` then `updateSolution()` |
| Applying move `k` | `applyHeuristics(k, solution)` (19 moves) |
| Cost | `sample.u[:, 0]` (raw `getTotalCost()`), also the comparison key in `solve` and the PSG2/uphill masks |
| Jump and beam | `predictJump` (E2E heat-map, `simple` or Hellinger over route adjacency, `construct_routes_from_predictions`), `predictBeam` (`constrainedBeamHH`), both reading `self.history` and VRP instance arrays |
| Final answer | `list_routes(self.bestRoute)` wrapped in a `Solution` |
| Sizes | `PARAM_NEDGES_TYPE` (19, also the jump's edge id), `PARAM_UI/UP/VI/VP_DIM`, `VRP_MAX_*`, `history.NUMBER_NODES` used as `l` and heat-map side |

## Interface

```python
class ProblemAdapter(abc.ABC):
    # sizes (read by core, history and model builders)
    n_moves: int                      # 19 for VRP; edge id n_moves means "jump"
    ui_dim: int; up_dim: int          # raw global features, global positional
    vi_dim: int; vp_dim: int          # raw per-element features, per-element positional
    n_elements: int                   # l: elements per solution (nNodes for VRP)
    code_length: int                  # length of the stored solution code t

    # solutions
    def new_solution(self, rng) -> Solution            # empty solution bound to the instance and rng
    def initial_solution(self, rng) -> Solution        # savings for VRP
    def warm_start(self, current, seed) -> WarmStart   # best solution + ordered (parent, move, solution) chain
    def apply_move(self, move_id, solution) -> None    # in place, as applyHeuristics
    def cost(self, solution) -> float
    def embed(self, solution) -> Sample                # today's embed_sample (u, v, t)
    def decode(self, code, solution) -> Solution       # today's get_solution body
    def is_feasible(self, solution) -> bool

class ProblemModule(abc.ABC):          # the jump; may hold a frozen or trained network
    def jump(self, history, best_code, iteration, n_jumps, rng) -> Solution
```

The core keeps: `HistoryHH` (graph bookkeeping, purge, PSG2, RW positional features,
generic `u[4..7]` slots), the moves model and `predictMove` with its masks and
fallbacks, the main loop (stagnation 12, basin cap 96, basins 32, iteration-127 beam
gate moves into the VRP module), and best tracking by raw cost.

`HistoryHH` changes only in how it is constructed: it takes `code_length`,
`n_moves` and the dims from the adapter instead of `NUMBER_NODES`, `NUMBER_VEHICLES`
and module constants, and `get_solution` delegates to `adapter.decode`. The method
`update(vertex, heuristic, sample)` and the fields `sample.u`, `sample.t` keep their
names, so `scripts/profiling/compare_trajectory.py` works against old and new checkouts.

`VRPAdapter(instance, problem_type)` wraps today's functions with no change in
order of random draws. `VRPHeatmapModule(instance, E2E_model, beam, device_id)`
holds today's `predictJump`, `predictBeam` and the `simple`/Hellinger/beam choice
(`iter > 127`, `no_jumps < 2`), and reads the history and best code it is given.

## Contract details (after review)

- **Search key.** The core compares and masks on float32 `Sample.u[:, 0]` (PSG2,
  uphill mask `<=`, best tracking, purge). The adapter defines that value. It must
  be tie-free where the problem has plateaus (JSSP: lexicographic key encoded into
  one float). `cost()` is for reporting only.
- **`Sample` returned by `embed`.** Core-owned slots: `u[0]` (search key, written
  by the adapter), `u[4..7]` (graph context, written by `HistoryHH`), `u[ui_dim:]`
  (random-walk positional features). The adapter owns `u[1..3]`, all of `v`, and
  `t`. `s = n_moves`, `l = n_elements`, `t` is a 1-D int32 array of length
  `code_length`.
- **Warm start.** `VRPAdapter.warm_start` runs today's loop verbatim: three
  `ALNSLocal` runs that all share and mutate `current` (`ALNS.setInitalSol` aliases
  it), the root sample embedded before ALNS, and the replay with parent `nId - 1`.
  No copies and no "true" parents, because either would change the trajectory.
- **Randomness.** Draw order is frozen. The VRP module keeps using the global
  `np.random` stream (beam search, the `predictMove` rescue) and `self.rand` where
  it does today. pyvrp moves use their fixed seed.
- **Imports.** `problems/` imports `historyHH`, `datastructures` and `beamHH`
  under the same top-level names as the core, so there is one `Sample`, one
  `HistoryHH` (the recorder's monkeypatch still applies) and one `CyclicEmbedder`.
  Instance arrays (`get_instance_settings`) are built lazily, at first use.
- **Reserved hooks, unused for now:** `cost_scale`, `loop_defaults` (12 / 96 / 32
  stay as they are), and the determinism rule for randomised moves. They change
  trajectories, so they come later as class B changes.
- **Dead code leaving the core:** the networkx `searchGraph` and `hashValues`.
  Neither feeds a decision. Verbose prints go through the adapter.

## Order of PRs

Each PR is checked with the trajectory test below.

1. **Adapter wired in.** Add `problems/base.py` and `problems/vrp.py` (`VRPAdapter`).
   `HyperHeuristic` and `HistoryHH` call the adapter for the initial solution, warm
   start, embedding, moves, decoding and sizes. The jump code is unchanged.
2. **Module extraction.** Move `predictJump`, `predictBeam`, the 127 gate and the
   `simple`/Hellinger choice into `VRPHeatmapModule`.
3. **Model builders.** Take dims and `n_moves` as arguments, with today's
   constants as defaults.

## Equivalence test

`compare_trajectory.py record` on `main` and on the branch, CPU, 1 thread, seeds
0 and 1, 300 iterations (covers simple and Hellinger jumps and the beam branch
after iteration 127), on `dataset/MVMoE_data/instance_0..2` (VRPTW) and
`dataset/NeuOpt_50/instance_0..2` (CVRP). On top of that, one 1500-iteration run
per problem, so that history eviction (more than 32 basins) and the basin cap are
reached. `diff` must print IDENTICAL for every pair. The recording holds every
stored solution's code, so final routes are compared as well. There is also one
`RunHH.py` smoke run with `verbose=True` per problem.
