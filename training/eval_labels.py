"""Label-fidelity check: score checkpoints on a held-out corpus under label variants.

  python -m training.eval_labels --model moves --problem vrptw --heldout DIR --models released scratch [PATH ...]

For every model and label variant, prints the held-out metrics with the trivial
baselines. The released checkpoint should beat the baselines clearly, and score best on
the variant that matches the labels it was trained on.
"""
import argparse
import json

import torch as th

from training import models
from training.core import checkpoint, corpus, tasks, trainer
from training.vrp.adapter import VRPAdapter

VARIANTS = [("default", True), ("cost", True), ("directed", True), ("undirected", True), ("directed", False), ("undirected", False)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["moves", "jump"], required=True)
    p.add_argument("--problem", choices=["vrptw", "cvrp"], required=True)
    p.add_argument("--heldout", required=True)
    p.add_argument("--models", nargs="+", default=["released", "scratch"])
    p.add_argument("--samples", type=int, default=300)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", default="")
    p.add_argument("--device", default="cuda" if th.cuda.is_available() else "cpu")
    a = p.parse_args()
    device = th.device(a.device)
    adapter = VRPAdapter(a.problem)
    shards = corpus.list_shards(a.heldout)
    variants = VARIANTS[1:] if a.model == "moves" else [("k1", 1), ("k4", 4)]
    results = []
    for (metric, opt) in variants:
        task = tasks.MovesTask(adapter, metric, opt) if a.model == "moves" else tasks.JumpTask(adapter, opt)
        held = trainer.fixed_samples(shards, task, a.seed, a.samples)
        for name in a.models:
            th.manual_seed(0)
            model = models.build(a.model)
            path = models.released_checkpoint(a.model, a.problem) if name == "released" else (None if name == "scratch" else name)
            if path:
                checkpoint.load(path, model, weights_only=True)
            r = {"model": name, "variant": f"{metric}/{opt}", **trainer.evaluate(model.to(device), task, held, device)}
            print(json.dumps(r, default=float), flush=True)
            results.append(r)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=1, default=float)


if __name__ == "__main__":
    main()
