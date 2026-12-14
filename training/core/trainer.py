"""Training loop: warm start, wall-clock budget, reproducible seeds.

Clock: the optimiser step. An *epoch* is `steps_per_epoch` optimiser steps; the
scheduler (StepLR(100, 0.998), as in the released checkpoints) steps when the epoch
count reaches a multiple of 100, which keeps `epoch == 100 * scheduler.last_epoch` as in
the released files. Each optimiser step accumulates gradients over `batch_size`
samples, one forward pass per sample: the pooling index in the GGCN aggregation mixes
blocks of a forward pass, so samples of different instances are never packed together.
"""
import json
import os
import random
import time
import typing

import numpy as np
import torch as th

from training.core import checkpoint, corpus, sampling


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    th.manual_seed(seed)


class SampleStream(th.utils.data.IterableDataset):
    """Endless, seeded stream of samples. Worker w of W reads shards w, w+W, ... and draws
    with its own generator, so the stream is fixed by (seed, number of workers)."""

    def __init__(self, shards: typing.Sequence[str], task, seed: int):
        self.shards, self.task, self.seed = list(shards), task, seed

    def __iter__(self):
        info = th.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        shards = self.shards[wid::nw] or self.shards
        records = [r for s in shards for r in corpus.read_shard(s)]
        children = [[sampling.children_lists(g) for g in r.graphs] for r in records]
        rng = np.random.default_rng([self.seed, wid])
        th.set_num_threads(1)
        while True:
            i = int(rng.integers(len(records)))
            b = self.task.sample_one(records[i], children[i], rng)
            if b is not None:
                yield b


def fixed_samples(shards, task, seed: int, count: int):
    """A fixed list of samples (held-out evaluation), the same for every model."""
    records = [r for s in shards for r in corpus.read_shard(s)]
    children = [[sampling.children_lists(g) for g in r.graphs] for r in records]
    rng = np.random.default_rng(seed)
    out, k = [], 0
    while len(out) < count and k < 20 * count:
        i = k % len(records); k += 1
        b = task.sample_one(records[i], children[i], rng)
        if b is not None:
            out.append(b)
    return out


def evaluate(model, task, samples, device) -> typing.Dict[str, float]:
    acc = None
    for b in samples:
        r = task.evaluate(model, b, device)
        acc = r if acc is None else {k: acc[k] + r[k] for k in acc}
    return task.summarise(acc)


class Trainer:
    def __init__(self, model, task, device, run_dir: str, *, lr: float = 1e-4, weight_decay: float = 1e-5,
                 batch_size: int = 48, steps_per_epoch: int = 8, warmup_steps: int = 0,
                 grad_clip: float = 0.0, log: typing.Optional[typing.Callable] = None):
        self.model, self.task, self.device, self.run_dir = model.to(device), task, device, run_dir
        # frozen parameters (requires_grad False, see models.apply_trainable) stay out of the optimiser
        self.opt = th.optim.Adam([q for q in model.parameters() if q.requires_grad], lr=lr, weight_decay=weight_decay)
        self.sched = th.optim.lr_scheduler.StepLR(self.opt, step_size=100, gamma=0.998)
        self.batch_size, self.steps_per_epoch = batch_size, steps_per_epoch
        self.warmup_steps, self.grad_clip = warmup_steps, grad_clip
        self.epoch, self.global_step = 0, 0
        self.log = log or (lambda rec: None)

    # ---- state -------------------------------------------------------------
    def load(self, path: str, weights_only: bool, lr: typing.Optional[float] = None) -> None:
        self.epoch = checkpoint.load(path, self.model, None if weights_only else self.opt,
                                     None if weights_only else self.sched, weights_only)
        info = th.load(path, map_location="cpu", weights_only=False).get("training_info", {})
        self.global_step = int(info.get("global_step", 0))
        if weights_only:
            # fresh optimiser; keep the epoch so the scheduler grid stays aligned
            self.sched.last_epoch = self.epoch // 100
        if lr is not None:
            for g in self.opt.param_groups:
                g["lr"] = lr ; g["initial_lr"] = lr
            self.sched.base_lrs = [lr for _ in self.sched.base_lrs]
        self.base_lr = [g["lr"] for g in self.opt.param_groups]

    def save(self, extra: typing.Dict) -> str:
        info = dict(extra, global_step=self.global_step)
        return checkpoint.save(os.path.join(self.run_dir, "checkpoints"), self.epoch, self.model,
                               self.opt, self.sched, info)

    # ---- loop --------------------------------------------------------------
    def run(self, stream, budget_seconds: float, max_epochs: int, eval_fn=None, eval_every: int = 0,
            info: typing.Optional[typing.Dict] = None) -> typing.Dict:
        info = info or {}
        if not hasattr(self, "base_lr"):
            self.base_lr = [g["lr"] for g in self.opt.param_groups]
        it = iter(stream)
        t0 = time.time()
        start_epoch, steps_here = self.epoch, 0
        if eval_fn:
            self.log({"event": "eval", "epoch": self.epoch, "global_step": self.global_step, **eval_fn(self.model)})
        stop = "max_epochs"
        while self.epoch - start_epoch < max_epochs:
            losses = []
            for _ in range(self.steps_per_epoch):
                self.model.train()
                if self.warmup_steps and steps_here < self.warmup_steps:
                    f = (steps_here + 1) / self.warmup_steps
                    for g, b in zip(self.opt.param_groups, self.base_lr):
                        g["lr"] = b * f
                self.opt.zero_grad(set_to_none=True)
                total = 0.0
                for _k in range(self.batch_size):
                    loss = self.task.loss(self.model, next(it), self.device)
                    loss.backward()
                    total += float(loss)
                if self.grad_clip:
                    th.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.opt.step()
                self.global_step += 1 ; steps_here += 1
                losses.append(total / self.batch_size)
            self.epoch += 1
            if self.epoch % 100 == 0:
                self.sched.step()
            rec = {"event": "train", "epoch": self.epoch, "global_step": self.global_step,
                   "loss": float(np.mean(losses)), "lr": self.opt.param_groups[0]["lr"],
                   "seconds": round(time.time() - t0, 1)}
            if eval_fn and eval_every and (self.epoch - start_epoch) % eval_every == 0:
                rec.update(eval_fn(self.model)); rec["event"] = "train+eval"
            self.log(rec)
            if time.time() - t0 >= budget_seconds:
                stop = "budget"
                break
        path = self.save({**info, "stop": stop, "seconds": round(time.time() - t0, 1)})
        final = {"event": "end", "stop": stop, "epoch": self.epoch, "global_step": self.global_step,
                 "checkpoint": path, "seconds": round(time.time() - t0, 1)}
        if eval_fn:
            final.update(eval_fn(self.model))
        self.log(final)
        return final


def jsonl_logger(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def log(rec):
        line = json.dumps(rec, default=float)
        print(line, flush=True)
        with open(path, "a") as f:
            f.write(line + "\n")
    return log
