# Rules for the research agent

Standing rules from Mahdi. The harness enforces what it can; the rest is checked by the
reviewer and the auditor.

1. **Performance first.** A significant gain is worth real complexity.
2. **Keep the method understandable.** The final solver should remain something a
   person can read and explain. Prefer the simpler of two ideas with similar effect.
   Very small gains are not worth much added complexity. The holdout keep rule holds a
   gain under 0.5 pp that adds more than 30 net code lines for a human decision.
3. **Simplifications are ideas too.** Removing a component, an option or a special case
   that does not pay for itself is a valid card. It is kept if it loses nothing beyond
   the 0.15 pp margin on gap and primal integral and stays within the memory margin.
   Each round's ideation should consider at least one simplification.
4. **Cards state the complexity and the memory.** Each card says roughly how many lines and options the
   change adds or removes, why that is worth it, and its expected peak-memory change
   (round 2: every arm of 0001 came in at x1.29 to x1.45 and no card predicted it).
5. **No duplicate work.** Before ideation and before any holdout decision, rebase the
   trunk on current `main` and check other workstreams' open and recently merged PRs
   that touch the same files. The baseline arm is always current `main`.
6. Plus the existing rules: options off by default for new behaviour, no protected
   paths, no reading of references, every choice between variants in a ledgered run,
   a reviewer's verdict on each card before implementation.
7. **Improve the learned modules; do not remove them** (Mahdi, 2026-12-14). Ablation
   arms that drop a network (e.g. `descend3-nonet`, which beat the move network at T2 in
   round 2) are diagnoses and bars to beat, never changes to keep. Ideas should target
   the module's shortcomings: cost per call, input features, labels, training. The
   shared, problem-agnostic move and jump networks are the method's core.
