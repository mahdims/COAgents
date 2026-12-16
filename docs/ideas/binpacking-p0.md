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

## Tools

- Generator: Berkey and Wang classes 1 to 6 and Martello and Vigo classes 7 to 10, with
  the class definitions written in the module docstring. They were written from the
  literature without network access; the published instance files were not used and
  the definitions were not checked against them.
- Decoder (`problems/binpacking/decoder.py`): exact bottom-left fill (lowest, then
  leftmost feasible position over all corner candidates, so holes are filled). A
  solution is the item-to-bin assignment plus the order in each bin.
- Lower bound (`problems/binpacking/bounds.py`): the best of the continuous bound,
  Martello and Vigo L1, an L2(p, q) bound and Fekete and Schepers dual feasible
  function products. `tests/test_binpacking.py` checks on 300 small instances that the
  bound never exceeds the brute-force optimum over bottom-left-fill solutions.
- Constructives: bottom-left fill first fit, finite first fit and finite best strip,
  15 deterministic sorted orders, then randomised orders. Level layouts are re-decoded
  with bottom-left fill; one that does not re-decode is not used (counted as "lost").
  Every kept solution is checked for overlap and bounds.
