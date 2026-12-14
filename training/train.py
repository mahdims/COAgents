"""Train or fine-tune the node/move model or the jump model.

Example (fine-tune the released VRPTW move model for 90 minutes):
  python -m training.train --model moves --problem vrptw --corpus $SCRATCH/corpus/vrptw100_train \
      --heldout $SCRATCH/corpus/vrptw100_heldout --init released --budget-minutes 90 --seed 1 \
      --run-dir $SCRATCH/runs/moves_ft_s1

Checkpoints go to <run-dir>/checkpoints/ in the released layout; point a solver at that
directory to use them. The released files under model/ are never written.
"""
import argparse
import json
import os
import subprocess

import torch as th

from training import models, registry
from training.core import checkpoint, corpus, tasks, trainer


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["moves", "jump"], required=True)
    p.add_argument("--problem", choices=registry.names(), required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--heldout", default="", help="held-out corpus for label metrics")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--init", default="released", help="released | scratch | path to a .pth")
    p.add_argument("--reset-optim", action="store_true", help="load weights only, fresh optimiser")
    p.add_argument("--lr", type=float, default=None, help="override the learning rate")
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=None, help="samples per optimiser step (paper: 48 / 16)")
    p.add_argument("--steps-per-epoch", type=int, default=None, help="optimiser steps per epoch (default 8 / 25)")
    p.add_argument("--budget-minutes", type=float, default=90.0)
    p.add_argument("--max-epochs", type=int, default=10 ** 9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--eval-samples", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=10, help="epochs")
    p.add_argument("--label-metric", default="cost", choices=["cost", "directed", "undirected", "default"],
                   help="moves: what 'closest to the reference' means (see docs/training/pipeline-design.md)")
    p.add_argument("--k-refs", type=int, default=1, help="jump: references per instance (closest is the target)")
    p.add_argument("--train-only", default="all",
                   help="all | adapter (the problem's declared input layers) | comma-separated name prefixes or globs; "
                        "everything else is frozen and the optimiser starts fresh")
    p.add_argument("--device", default="cuda" if th.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    a = parse_args()
    trainer.seed_everything(a.seed)
    device = th.device(a.device)
    adapter = registry.family(a.problem).adapter(a.problem)
    task = tasks.MovesTask(adapter, a.label_metric) if a.model == "moves" else tasks.JumpTask(adapter, a.k_refs)
    model = models.build(a.model, a.problem)
    patterns = models.trainable_patterns(a.train_only, a.model, a.problem)
    n_train, n_total = models.apply_trainable(model, patterns)
    bs = a.batch_size or (48 if a.model == "moves" else 16)
    spe = a.steps_per_epoch or (8 if a.model == "moves" else 25)
    log = trainer.jsonl_logger(os.path.join(a.run_dir, "log.jsonl"))
    tr = trainer.Trainer(model, task, device, a.run_dir, batch_size=bs, steps_per_epoch=spe,
                         warmup_steps=a.warmup_steps, log=log)
    init_path = models.released_checkpoint(a.model, a.problem) if a.init == "released" else (None if a.init == "scratch" else a.init)
    if init_path:
        # a partial optimiser cannot take the released optimiser state
        tr.load(init_path, weights_only=a.reset_optim or patterns is not None, lr=a.lr)
    elif a.lr is not None:
        for g in tr.opt.param_groups:
            g["lr"] = a.lr
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    info = {"args": vars(a), "commit": commit, "corpus": corpus.manifest_hash(a.corpus) if os.path.exists(os.path.join(a.corpus, "manifest.json")) else None,
            "init": init_path, "init_hash": checkpoint.file_hash(init_path) if init_path else None,
            "trainable_params": n_train, "total_params": n_total, "trainable_patterns": patterns,
            "start_epoch": tr.epoch, "start_global_step": tr.global_step}
    log({"event": "start", **info})
    eval_fn = None
    if a.heldout:
        held = trainer.fixed_samples(corpus.list_shards(a.heldout), task, seed=12345, count=a.eval_samples)
        eval_fn = lambda m: trainer.evaluate(m, task, held, device)
    stream = trainer.SampleStream(corpus.list_shards(a.corpus), task, a.seed)
    loader = th.utils.data.DataLoader(stream, batch_size=None, num_workers=a.workers,
                                      prefetch_factor=8 if a.workers else None, persistent_workers=a.workers > 0)
    tr.run(loader, a.budget_minutes * 60, a.max_epochs, eval_fn, a.eval_every, info)


if __name__ == "__main__":
    main()
