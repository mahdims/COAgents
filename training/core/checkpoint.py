"""Checkpoints in the layout of the released ones.

Files are named `checkpoint_epoch_<epoch>.pth` and hold `epoch`, `model_state_dict`,
`optimizer_state_dict` and `scheduler_state_dict`, so `model/inferance.py` loads a
trained model unchanged. The released files were written from DataParallel and carry
a `module.` prefix; both forms are read.
"""
import hashlib
import os
import typing

import torch as th

CKPT_PREFIX = "checkpoint_epoch_"


def latest(checkpoint_dir: str) -> typing.Optional[str]:
    best, best_epoch = None, -1
    for f in os.listdir(checkpoint_dir):
        if f.startswith(CKPT_PREFIX) and f.endswith(".pth"):
            tail = f[len(CKPT_PREFIX):-4]
            if tail.isdigit() and int(tail) > best_epoch:
                best, best_epoch = os.path.join(checkpoint_dir, f), int(tail)
    return best


def strip_module(state: typing.Dict[str, th.Tensor]) -> typing.Dict[str, th.Tensor]:
    return {(k[len("module."):] if k.startswith("module.") else k): v for k, v in state.items()}


def load(path: str, model: th.nn.Module, optimizer=None, scheduler=None, weights_only: bool = False) -> int:
    ckpt = th.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(strip_module(ckpt["model_state_dict"]))
    if not weights_only:
        if optimizer is not None and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    return int(ckpt.get("epoch", 0))


def save(checkpoint_dir: str, epoch: int, model, optimizer, scheduler,
         extra: typing.Optional[typing.Dict] = None) -> str:
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, f"{CKPT_PREFIX}{epoch}.pth")
    state = {"epoch": epoch, "model_state_dict": model.state_dict(),
             "optimizer_state_dict": optimizer.state_dict(),
             "scheduler_state_dict": scheduler.state_dict()}
    if extra:
        state["training_info"] = extra
    th.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)
    return path


def file_hash(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]
