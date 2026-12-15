# Job shop search without learning: first baselines (E2)

Runs of `scripts/jssp/baselines.py` on Taillard instances, before any network is trained. The loop has the shape of the core: basins grow until 12 steps without a new best or 96 solutions, then the kick jump restarts from the perturbed best. Nodes are picked uniformly from the basin. Controllers differ only in how they pick the move. Budget: 10 CPU seconds of the process per run, from the Giffler-Thompson/MWKR start. Instances ta01–ta10 (15x15) and ta21–ta25 (20x20), seeds 0 and 1.

## Results

Mean gap to best known, % (15 instances, seeds [0, 1], 10.0 CPU s)

| controller | mean gap | wins | steps | share of CPU per move |
|---|---|---|---|---|
| bandit | 2.96 | 4/30 | 40178 | 60 1 10 22 2 2 1 2 |
| random | 2.21 | 16/30 | 1584 | 1 5 74 0 1 13 5 1 |
| roulette | 2.50 | 12/30 | 6603 | 5 14 49 2 4 11 8 7 |
| only n7_descent | 6.31 | 0/30 | 42522 | - |
| only n5_tabu_short | 4.36 | 0/30 | 3640 | - |
| only n7_tabu_long | 2.73 | 9/30 | 277 | - |
| only n4_descent | 8.25 | 0/30 | 57366 | - |
| only bottleneck | 8.10 | 0/30 | 20331 | - |
| only job_reinsertion | 6.84 | 0/30 | 1515 | - |
| only ruin_recreate | 7.08 | 0/30 | 3879 | - |
| only kick | 6.16 | 0/30 | 19591 | - |

Move order for the CPU shares: n7_descent, n5_tabu_short, n7_tabu_long, n4_descent, bottleneck, job_reinsertion, ruin_recreate, kick

"Wins" counts the runs in which a controller found the best makespan of all eleven controllers on that instance and seed. "Steps" is the mean number of move calls.

By size, the mean gap of random choice / the best single move (N7 long tabu):

| set | random | only N7 long tabu |
|---|---|---|
| ta01–ta05 | 1.49 | 1.86 |
| ta06–ta10 | 1.40 | 1.88 |
| ta21–ta25 | 3.75 | 4.46 |

Paired over the 30 runs, random choice ends 7.2 makespan units better than the long tabu alone on average: better in 18 runs, tied in 2, worse in 10.

## What this says

- **The moves are not redundant.** No single move wins everywhere. The best single move (N7 long tabu, 2.73 %) is beaten by a uniform mix of all eight (2.21 %). The design's gate for E2 (section 4.3) was that the set gets revised if one move wins almost everywhere; it doesn't, so the set stands for training.
- **Cheap moves are not enough alone.** The descents, bottleneck, reinsertion, ruin-and-recreate and kick each end 5 to 8 % above best known when used alone. They matter as complements: the random mix spends 74 % of its CPU in the long tabu, but the other 26 % is what beats the tabu alone.
- **Reward per CPU second misleads the adaptive controllers.** The bandit and roulette reward improvement per second, which favours the very cheap N7 descent (60 % of the bandit's CPU) and ends worse than uniform choice. This is the time-normalised labelling problem of design section 6.3 showing up already. The trained move agent must not learn from per-second improvement alone; the E3 comparison of time-normalised and fixed-budget labels is needed.
- **There is room for the networks to help.** The uniform mix is a weak policy (it ignores the state), yet it already leads. A learned node and move choice that does better than random is the E3 target.

## The SLIM jump (Level 0, design section 5)

Same runs with random move choice, but the jump is the frozen SLIM network instead of the kick (`--jump slim`). The network proposes 16 schedules. Each keeps the best solution's schedule up to a random time between 20 and 80 % of its makespan; the first jump samples whole schedules. The jump keeps the proposal farthest in machine order from the best solution, among those within 5 % of the best proposal. Torch runs on one thread so that CPU budgets compare.

| set | kick jump | SLIM jump | SLIM better / tied / worse |
|---|---|---|---|
| ta01–ta05 (15x15) | 1.49 | 1.81 | 2 / 1 / 7 |
| ta06–ta10 (15x15) | 1.40 | 1.32 | 4 / 2 / 4 |
| ta21–ta25 (20x20) | 3.75 | 3.06 | 7 / 0 / 3 |
| all | 2.21 | 2.06 | 13 / 3 / 14 |

The SLIM jump costs CPU: about 0.1 to 0.4 s per jump, so runs make about 870 move calls and 68 jumps against 1,584 calls and 126 jumps with the kick. On 20x20 it pays off (0.7 points lower gap, better in 7 of 10 runs). On 15x15 it is even or worse. Ten runs per size are too few to call either difference firm. Taken together, the SLIM jump is worth keeping as the default for larger instances, and the larger Taillard sizes should be checked next.

### Larger instances, and a cheaper SLIM jump

The same comparison on 30x15 (ta31–ta35) and 30x20 (ta41–ta45) with 20 CPU s per run, plus a SLIM jump with 4 proposals instead of 16 (`--slim-k 4`) on every size. Each cell is the mean gap to best known (%) over 5 or 10 instances and 2 seeds, random move choice:

| set | kick | SLIM, 16 | SLIM, 4 | SLIM 4 against kick: better / tied / worse | jumps per run: kick / SLIM 16 / SLIM 4 |
|---|---|---|---|---|---|
| ta01–ta10 (15x15, 10 s) | 1.45 | 1.56 | 1.50 | 8 / 2 / 10 | 141 / 79 / 112 |
| ta21–ta25 (20x20, 10 s) | 3.75 | 3.06 | 3.06 | 7 / 1 / 2 | 97 / 47 / 75 |
| ta31–ta35 (30x15, 20 s) | 2.80 | 3.06 | 2.77 | 4 / 1 / 5 | 291 / 58 / 122 |
| ta41–ta45 (30x20, 20 s) | 3.86 | 5.66 | 4.61 | 4 / 0 / 6 | 247 / 45 / 96 |

On 30x20, 16 SLIM proposals per jump use most of the budget: 45 jumps and about 700 move calls per run, against about 3,350 calls with the kick. That run is worse than the kick in all 10 cases. Four proposals recover most of the loss. The gain on 20x20 holds with 4 proposals, but it does not extend to the 30-job sets.

Conclusion for now: the kick stays the default jump. Neither SLIM setting is better than the kick on every size. The 20x20 result may be specific to ta21–ta25, where the kick does unusually badly. The loop jumps very often (every 12 steps without improvement), which favours a cheap jump. A frozen generator would pay off with fewer, better-placed jumps, which is the core's decision and part of E3, not of the jump module.

L2D as a second proposer is deferred. Its greedy schedules are further from optimal than SLIM's, about 20 to 30 % on Taillard by its paper, and SLIM already shows that proposal quality is not what limits the jump here.

Note on instance files: the Taillard files in the SLIM repository differ from JSPLIB's (and Taillard's originals) in 4 to 8 processing times on each of ta01–ta10, all off by one (for example 56 instead of 57). This repository uses JSPLIB's files. SLIM's published results on ta01–ta10 are for its own files.

## Headroom on generated dev instances (shared-modules plan, step 1 of section 7)

Decisions now use generated dev instances (training/jssp/instances.py, seeds 30M and up): 25 each of 15x15, 20x15, 20x20 and 30x15, 2 seeds, 10 CPU s, the kick jump, the core's stagnation rule. Gaps are to the trivial lower bound, so their absolute level means little; the differences are what count. Each row is the paired difference from uniform random, in points of gap (positive = worse), with 95 % intervals clustered by instance. The oracles charge only the CPU of the trial they keep.

| arm | runs | minus random |
|---|---|---|
| random again (A/A; same seeds, so only the CPU cutoff differs) | 200 | +0.05 ± 0.02 |
| one-step move oracle: every move from the node, best kept | 200 | +0.05 ± 0.15 |
| node oracle: a random move tried on 8 basin nodes | 96 | −0.13 ± 0.24 |
| joint oracle: 4 nodes x 8 moves | 96 | +0.14 ± 0.23 |
| descent oracle: moves scored after one descent sweep | 96 | +0.21 ± 0.25 |
| jump after 3 / 6 / 24 / 48 steps without a basin minimum (core: 12) | 200 each | +0.15 / +0.17 / +0.13 / +0.11, each ± 0.15 |
| no jumps at all | 200 | +0.41 ± 0.16 |
| only the long N7 tabu | 200 | +0.61 ± 0.20 |
| random over the other seven moves | 200 | +2.08 ± 0.26 |
| one-step move oracle with all its CPU charged | 200 | +0.74 ± 0.17 |

Random as an anytime curve (63 instance runs, seed 0): 19.04 % at 1 s, 18.54 at 2 s, 17.98 at 5 s, 17.85 at 10 s, 17.61 at 30 s, 17.42 at 100 s.

What this says:
- The move mix matters a great deal. Without the long tabu the search is 2 points worse, and with only the long tabu it is 0.6 points worse.
- Jumping helps (no jumps: 0.4 points worse), but when to jump does not matter between 3 and 48 steps.
- Beyond that coarse mix, no step-level choice helps: not move, node, both, or a two-step label. The oracles see more than any learned controller could, and they are no better than random.
- The search is mostly the long tabu: about 70 % of the CPU under random choice and over 90 % under the oracles. That tabu is itself a complete local search.
- Ten times the CPU (10 s to 100 s) buys 0.43 points. A controller would have to be about three times as CPU-efficient as random to gain 0.3 points at 10 s. None of the oracles comes close.

So, with this move set and budget, job shop shows no learnable headroom for the controller. Plan section 7, step 1, would not pass.

### Splitting the long tabu does not create fair headroom

The long tabu was also tried in pieces: 50-step segments of one N7 tabu walk that resume their position and tabu list when called again on the schedule they returned. Ten segments in a row reproduce the 500-step walk exactly. The idea was that the controller would then make the choices the long tabu makes internally. On the same 100 instances:

| arm (segmented move set) | runs | difference |
|---|---|---|
| random, against random on the default set | 200 | +1.46 ± 0.21 |
| one-step move oracle (free), against segmented random | 96 | −1.11 ± 0.30 |
| node oracle (free), against segmented random | 96 | −0.94 ± 0.28 |
| one-step move oracle (free), against random on the default set | 96 | +0.40 |

The oracles find a lot of headroom over segmented random, but only because segmenting makes random 1.5 points worse. The best oracle on the segmented set is still worse than plain random on the default set. This is headroom made by weakening the floor, so the segmented set was not kept: it fails the gate of being within 0.15 points of the default floor.

**Conclusion.** At a 10 s budget on 15x15 to 30x15 instances, the job shop controller has no learnable headroom over uniform random with a sound move set. As a transfer target for the move network, job shop would measure nothing: every arm of the scorecard would tie with the floor. It remains usable as a target for the search loop and the frozen-generator jump, and possibly at other budgets or with a different move set, but neither is planned here.

## Not covered

- Larger instances (30x20 and up), longer budgets, more seeds. The machine was heavily loaded during these runs; CPU-time budgets keep that from changing the results much, but wall-clock times are not comparable.
- The L2D proposer (design section 5): deferred, see above.
- DMU instances: JSPLIB does not include them.

## Reproduce

```bash
python scripts/jssp/baselines.py run --instances ta01 ta02 ta03 ta04 ta05 --seeds 0 1 --seconds 10 --out runs.jsonl
python scripts/jssp/baselines.py report runs.jsonl
```
