# 2D bin packing, admission gate step P0: room above the bound

Step P0 of the admission gate in `docs/ideas/shared-modules-plan.md` (sections 11.3
and 11.4): before any move is written, is there room between a strong lower bound and
what multi-start constructive heuristics reach? If few instances have room, the bin
packing test ends here.

## Pre-registration (fixed before the run)

- **Instances.** Generated dev instances (`problems/binpacking/instance.py`), indices
  0 to 49 of every class (1 to 10) and size (100, 200, 500 items): 1,500 instances.
  Gate instances from G0 on use indices 50 and up, never these.
- **Starts.** One multi-start run of 3,000 starts per instance
  (`problems/binpacking/constructive.py`); the count after 300 starts is read from the
  same run. Early stop when the bound is reached, since a gap of 0 is final. The 10x
  ratio stands in for "a long run of the floor", which cannot exist before moves do.
- **Keep a cell** (class and size) if at least 25 of 50 instances have a gap of at
  least one bin at 3,000 starts and the median bound is at least 20 bins.
- **Firm cell**: kept, and at least 10 of 50 have a gap of 2 or more (a gap of 1 can
  be the bound's looseness; a gap of 2 is unlikely to be).
- **Still shrinking**: the share with gap >= 1 falls by more than 10 points from 300 to
  3,000 starts. Such a cell is extended once to 30,000 starts and judged there.
- **Proceed past P0** if there are at least 4 kept cells, covering at least 2 classes
  and 2 sizes, with at least 150 instances of gap >= 1 in total and at least 1 firm
  cell. Otherwise stop.
- Rules are applied per cell; individual instances are never filtered.

Everything is single-threaded, process CPU time, one instance per worker.

## Result: P0 passes

12 of the 30 cells are kept (8 of them firm), in classes 3, 5, 7, 8 and 10 and at all
three sizes, with 507 instances that have at least one bin of room (class 3 at 100
items counted at 30,000 starts, where 28 have room). The pre-registered rule to proceed
past P0 (at least 4 kept cells, 2 classes, 2 sizes, 150 instances, one firm cell) is
met, so the rule says proceed to the adapter and G0.

The verdict does not rest on class 10, whose bound is the weakest (below): without it
there are still 10 kept cells, 6 firm, with 407 instances with room.

Room is small. Mean excess over the bound in kept cells is 1.2 to 4.7 %, and at 100
and 200 items most room is exactly one bin. The cells where differences between arms can
be resolved in bins are those at 500 items.

| class | sizes kept | verdict |
|---|---|---|
| 1 (BW, [1,10] in 10x10) | none | under 25 of 50 with room at every size |
| 2, 4, 6 (BW, small items in large bins) | none | 3 to 17 bins; the bound is met or the cell is below 20 bins, as expected |
| 3 (BW, [1,35] in 40x40) | 100, 200, 500 | 200 and 500 firm |
| 5 (BW, [1,100] in 100x100) | 100, 200, 500 | 200 and 500 firm |
| 7, 8 (MV, long or tall items) | 200, 500 | 500 firm |
| 9 (MV, mostly big items) | none | the bound is met on 70 to 86 % of instances |
| 10 (MV, mostly small items) | 200, 500 | both firm; 100 dropped (median bound 15 bins) |

The one cell whose room shrank by more than 10 points from 300 to 3,000 starts (class 3,
100 items: 37 then 30) was extended to 30,000 starts as registered: 28 of 50 keep room,
so it stays kept (not firm: 2 instances with a gap of 2).

### Full table

"Room" counts instances with the best constructive solution at least one bin above the
bound. Gap 0/1/2+ is the number of instances by gap in bins. Excess is the mean of
gap / bound. "LB by" counts which bound first attains the maximum, in the order L0, L1,
L2, DFF. "Early stop" counts instances where a start reached the bound. "Last impr." is
the median start number at which the final count was first reached. "Shelf lost" counts
level layouts that bottom-left fill did not re-decode (in brackets: those that had fewer
bins than the best solution at that moment).

| class | n | inst | median LB | room @300 | room @3000 | gap 0/1/2+ @300 | gap 0/1/2+ @3000 | excess % @3000 | LB by L0/L1/L2/DFF | early stop | last impr. (median) | best by blf/fbs/fff | ms per start | shelf lost (better) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | 50 | 33 | 16 | 12 | 34/15/1 | 38/12/0 | 0.78 | 7/1/0/42 | 38 | 2 | 48/2/0 | 0.41 | 848 (2) | dropped |
| 1 | 200 | 50 | 64 | 15 | 10 | 35/15/0 | 40/10/0 | 0.33 | 6/0/0/44 | 40 | 2 | 50/0/0 | 0.82 | 2233 (0) | dropped |
| 1 | 500 | 50 | 155 | 27 | 24 | 23/24/3 | 26/22/2 | 0.35 | 6/0/0/44 | 26 | 3 | 50/0/0 | 2.41 | 8919 (0) | dropped |
| 2 | 100 | 50 | 4 | 1 | 0 | 49/1/0 | 50/0/0 | 0.00 | 50/0/0/0 | 50 | 1 | 50/0/0 | 0.71 | 407 (0) | dropped |
| 2 | 200 | 50 | 7 | 1 | 1 | 49/1/0 | 49/1/0 | 0.29 | 50/0/0/0 | 49 | 1 | 50/0/0 | 2.53 | 1154 (0) | dropped |
| 2 | 500 | 50 | 17 | 0 | 0 | 50/0/0 | 50/0/0 | 0.00 | 50/0/0/0 | 50 | 1 | 50/0/0 | 14.56 | 0 (0) | dropped |
| 3 | 100 | 50 | 22 | 37 | 30 | 13/33/4 | 20/26/4 | 3.30 | 11/8/0/31 | 20 | 3 | 48/2/0 | 0.37 | 14672 (1) | shrinking kept |
| 3 | 200 | 50 | 44 | 40 | 36 | 10/23/17 | 14/23/13 | 2.40 | 11/1/0/38 | 14 | 3 | 49/1/0 | 0.81 | 27143 (1) | firm |
| 3 | 500 | 50 | 105 | 46 | 45 | 4/13/33 | 5/12/33 | 1.99 | 13/0/0/37 | 5 | 3 | 50/0/0 | 2.85 | 49979 (0) | firm |
| 4 | 100 | 50 | 4 | 7 | 7 | 43/7/0 | 43/7/0 | 4.33 | 50/0/0/0 | 43 | 1 | 50/0/0 | 0.71 | 5709 (0) | dropped |
| 4 | 200 | 50 | 7 | 7 | 7 | 43/7/0 | 43/7/0 | 2.14 | 50/0/0/0 | 43 | 1 | 50/0/0 | 2.46 | 7981 (0) | dropped |
| 4 | 500 | 50 | 17 | 11 | 11 | 39/11/0 | 39/11/0 | 1.37 | 50/0/0/0 | 39 | 1 | 50/0/0 | 14.46 | 15049 (0) | dropped |
| 5 | 100 | 50 | 28 | 33 | 32 | 17/22/11 | 18/23/9 | 3.01 | 4/11/0/35 | 18 | 3 | 49/1/0 | 0.42 | 6798 (3) | kept |
| 5 | 200 | 50 | 53 | 46 | 45 | 4/14/32 | 5/15/30 | 3.30 | 4/7/0/39 | 5 | 3 | 48/2/0 | 0.96 | 18480 (2) | firm |
| 5 | 500 | 50 | 134 | 47 | 47 | 3/3/44 | 3/4/43 | 2.36 | 0/1/0/49 | 3 | 3 | 49/1/0 | 3.52 | 35967 (0) | firm |
| 6 | 100 | 50 | 3 | 21 | 19 | 29/21/0 | 31/19/0 | 12.67 | 50/0/0/0 | 31 | 1 | 50/0/0 | 0.80 | 14132 (0) | dropped |
| 6 | 200 | 50 | 6 | 13 | 11 | 37/13/0 | 39/11/0 | 3.87 | 50/0/0/0 | 39 | 1 | 50/0/0 | 2.86 | 11911 (7) | dropped |
| 6 | 500 | 50 | 15 | 24 | 24 | 26/24/0 | 26/24/0 | 3.28 | 50/0/0/0 | 26 | 1 | 50/0/0 | 16.32 | 31179 (18) | dropped |
| 7 | 100 | 50 | 26 | 29 | 24 | 21/28/1 | 26/24/0 | 1.80 | 0/9/0/41 | 26 | 3 | 50/0/0 | 0.42 | 450 (0) | dropped |
| 7 | 200 | 50 | 54 | 42 | 38 | 8/30/12 | 12/32/6 | 1.64 | 0/7/0/43 | 12 | 3 | 49/1/0 | 0.99 | 996 (0) | kept |
| 7 | 500 | 50 | 131 | 50 | 50 | 0/10/40 | 0/18/32 | 1.34 | 0/1/0/49 | 0 | 3 | 50/0/0 | 3.65 | 3055 (0) | firm |
| 8 | 100 | 50 | 27 | 27 | 22 | 23/27/0 | 28/22/0 | 1.66 | 0/9/0/41 | 28 | 3 | 50/0/0 | 0.41 | 1781 (0) | dropped |
| 8 | 200 | 50 | 53 | 42 | 38 | 8/32/10 | 12/31/7 | 1.68 | 0/6/0/44 | 12 | 3 | 49/1/0 | 0.87 | 7768 (0) | kept |
| 8 | 500 | 50 | 131 | 48 | 48 | 2/14/34 | 2/24/24 | 1.17 | 0/0/0/50 | 2 | 3 | 50/0/0 | 3.14 | 30272 (0) | firm |
| 9 | 100 | 50 | 69 | 7 | 7 | 43/7/0 | 43/7/0 | 0.21 | 0/26/1/23 | 43 | 1 | 49/1/0 | 0.60 | 15 (0) | dropped |
| 9 | 200 | 50 | 138 | 11 | 11 | 39/11/0 | 39/11/0 | 0.16 | 0/10/0/40 | 39 | 1 | 48/2/0 | 1.17 | 96 (0) | dropped |
| 9 | 500 | 50 | 344 | 15 | 15 | 35/15/0 | 35/15/0 | 0.09 | 0/0/0/50 | 35 | 1 | 46/4/0 | 4.16 | 447 (0) | dropped |
| 10 | 100 | 50 | 15 | 40 | 38 | 10/33/7 | 12/35/3 | 5.44 | 48/0/0/2 | 12 | 3 | 50/0/0 | 0.32 | 41145 (0) | dropped |
| 10 | 200 | 50 | 29 | 50 | 50 | 0/27/23 | 0/32/18 | 4.67 | 47/0/0/3 | 0 | 3 | 50/0/0 | 0.79 | 70061 (1) | firm |
| 10 | 500 | 50 | 72 | 50 | 50 | 0/0/50 | 0/0/50 | 3.58 | 49/0/0/1 | 0 | 3 | 50/0/0 | 3.30 | 74774 (8) | firm |

### Reading

- **The count is an upper bound on room.** A gap can come from a weak heuristic or from
  a loose bound. Two things limit the second: the bound is the best of four (the dual
  feasible function bound is strictly above L0, L1 and L2 on 71 to 90 % of instances of
  classes 1, 3, 5, 7, 8 and 9), and in the firm cells 13 to 50 of 50 instances have a
  gap of 2 or more. Class 10 is the weak spot: its bound is almost always the
  continuous one, so part of its 3.6 to 5.4 % excess may be bound looseness.
- **Random restarts add little.** The best solution is a bottom-left fill first fit
  in 1,482 of 1,500 instances, and it mostly comes from the 15 sorted orders; random
  orders improved the count on 0 to 61 of 150 instances per class. The share with a gap of
  at least one bin is stable from 300 to 3,000 starts in the firm cells, but the
  number with a gap of 2 or more was still falling (class 7 at 500 items 40 to 32,
  class 8 at 500 items 34 to 24, class 10 at 200 items 23 to 18, class 7 at 200 items 12
  to 6). The 2+ counts are therefore an upper bound on large room. The constructive reference
  for G1 is therefore weak, and the floor must beat it clearly.
- **Level layouts mostly do not survive re-decoding**, but rarely matter: in 28 of
  1,500 instances some lost level layout had fewer bins than the best solution so far,
  14 of them in class 6, which is dropped anyway. Among kept cells, class 10 at 500
  items has 6 such instances and the others at most 2. The search works in the
  bottom-left fill space, so those level layouts are outside it; this does not change
  any verdict (every class 10 instance at 500 items has a gap of 2 or more).
- **Cost.** 0.3 to 4 ms per start in kept cells; 14 to 16 ms in classes 2, 4 and 6 at
  500 items (many items per bin), which confirms they are costly and dropped.

### Not settled here

- The search key's tie-break (section 11.4) is chosen by the stronger floor, which
  needs moves; it is left to the adapter stage.
- The bound test compares with the brute-force optimum over bottom-left-fill solutions,
  which is at least the true optimum, so it shows that the bound is valid for those
  instances only up to that gap; it does not show how tight the bound is.
- The table above is produced with
  `p0_room.py report 2026-12-16_p0.jsonl --ext 2026-12-16_p0_ext_c3n100.jsonl`; without
  the extension file class 3 at 100 items shows as pending and is not counted.
- No calibration on the published instances (report-only; they were not downloaded): the
  share of instances where the bound equals the best known value per class is not
  known, so bound strength is judged from the gap distribution only.
- The class definitions in the generator were written from the literature and not yet
  checked line by line against Berkey and Wang (1987) and Martello and Vigo (1998); the
  copies fetched could not be read as text.

Raw records: `agents/workstreams/binpacking-gate/reports/2026-12-16_p0.jsonl` and
`2026-12-16_p0_ext_c3n100.jsonl` (outside the repository).

## Tools

- Generator: Berkey and Wang classes 1 to 6 and Martello and Vigo classes 7 to 10, with
  the class definitions written in the module docstring. They were written from the
  literature; the published instance files were not used and the definitions were not
  checked against them (see "Not settled here").
- Decoder (`problems/binpacking/decoder.py`): exact bottom-left fill (lowest, then
  leftmost feasible position over all corner candidates, so holes are filled). A
  solution is the item-to-bin assignment plus the order in each bin.
- Lower bound (`problems/binpacking/bounds.py`): the best of the continuous bound,
  Martello and Vigo L1, a simplified L2(p, q) bound in the style of Martello and Vigo
  (not their published L2) and Fekete and Schepers dual feasible
  function products. `tests/test_binpacking.py` checks on 300 small instances that the
  bound never exceeds the brute-force optimum over bottom-left-fill solutions.
- Constructives: bottom-left fill first fit, finite first fit and finite best strip,
  15 deterministic sorted orders, then randomised orders. Level layouts are re-decoded
  with bottom-left fill; one that does not re-decode is not used (counted as "lost").
  Every kept solution is checked for overlap and bounds.
