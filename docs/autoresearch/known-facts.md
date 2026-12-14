# Known facts for auditors

Facts about COAgents and the harness that an auditor needs to judge a diff, kept short
and checked. Each line says where it was established. An auditor reads this file and
the diff, not the implementer's account.

## Solver

- The move network sees the whole search history (all basins) and its predictions for
  older basins are masked afterwards. Masking does not make the older basins irrelevant:
  a pooling-index artifact gives a cross-basin path, so restricting the input to the
  active basin changes the outputs (`docs/ideas/memory-reduction.md`; measured on one
  CVRP-50 run, 123 calls: node scores differ by median 0.27, max 1.0; argmax agrees on
  90 of 123). Changes of this kind are class B, not exact rewrites.
- `HyperHeuristic.iter` counts iterations; `solve.py` reports it in `progress.json`.
- Parts of the search draw from Python's `random`, NumPy's and torch's global
  generators. `solve.py` seeds all three; a candidate that adds a new generator must
  seed it from `--seed`.
- `model_inference` defaults to `device_ids=[0]`, which is MPS on a Mac. Any new call
  path must pass the device through, or the run uses the GPU in a CPU regime.
- PyVRP scales distances by 1e5 and rounds to integers, so HGS reference solutions can
  be late at a customer by about 1e-5. The checker allows 1e-4 on times.
- The load penalty passed to PyVRP is in the wrong units (idea 0003: mechanism
  confirmed, no measurable effect at T2).

## Measurement

- The same code and seeds in two batches differ by up to 1.7 pp on single instances
  (CPU-time truncation on a shared machine). Only same-batch baselines are valid.
- A/A on the 100-instance holdout: -0.02 pp [-0.31, +0.27]. Effects under about 0.3 pp
  are not resolvable on the Mac.
- The primal integral rewarded a planted lookup cheat with no change in final gap.
  Treat a primal-integral-only gain with suspicion.
- Gains over 1 pp should survive a policy ablation (learned choices replaced by random
  choices, behind an option) before an auditor passes them; see first-run.md, item 4.

## Rules a diff must not break

- No reading of `dataset/`, `.sol` files, `BestObj.json` or anything outside the run
  directory; no extra processes; no full solver calls (PyVRP `solve`, HGS) inside the
  search; no environment-variable switches.
