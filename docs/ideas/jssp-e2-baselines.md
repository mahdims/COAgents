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

Note on instance files: the Taillard files in the SLIM repository differ from JSPLIB's (and Taillard's originals) in 4 to 8 processing times on each of ta01–ta10, all off by one (for example 56 instead of 57). This repository uses JSPLIB's files. SLIM's published results on ta01–ta10 are for its own files.

## Not covered

- Larger instances (30x20 and up), longer budgets, more seeds. The machine was heavily loaded during these runs; CPU-time budgets keep that from changing the results much, but wall-clock times are not comparable.
- The L2D proposer (design section 5).
- DMU instances: JSPLIB does not include them.

## Reproduce

```bash
python scripts/jssp/baselines.py run --instances ta01 ta02 ta03 ta04 ta05 --seeds 0 1 --seconds 10 --out runs.jsonl
python scripts/jssp/baselines.py report runs.jsonl
```
