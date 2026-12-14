"""Model construction with the released hyper-parameters (model/inferance.py).

Problem-specific input widths and move counts come from the problem's registry entry;
everything else (the trunk) is the same for every problem.
"""
import fnmatch
import typing

from training import paths  # noqa: F401  (puts model/ on sys.path)
from training import registry
from model import (PARAM_U_DIM, PARAM_V_DIM, PARAM_EZ_DIM, PARAM_GGCN0_Z_DIM, PARAM_GGCN0_DROP,  # noqa: E402
                   PARAM_TRANS0_NHEAD, PARAM_TRANS0_Z_DIM, PARAM_TRANS0_DROP, PARAM_LOSS_Z_DIM,
                   PARAM_DACT_NHEAD, PARAM_DACT_HIDDEN, HeuristicNet)
from layerE2E import E2ENet  # noqa: E402


def build(kind: str, problem: str = "vrptw"):
    d = registry.family(problem).model_dims(problem)
    if kind == "moves":
        return HeuristicNet(d["ui_dim"], d["up_dim"], PARAM_U_DIM, d["vi_dim"], d["vp_dim"], PARAM_V_DIM,
                            d["n_moves"], PARAM_EZ_DIM, PARAM_GGCN0_Z_DIM, PARAM_GGCN0_DROP,
                            PARAM_TRANS0_NHEAD, PARAM_TRANS0_Z_DIM, PARAM_TRANS0_DROP, PARAM_LOSS_Z_DIM, True, True)
    if kind == "jump":
        return E2ENet(d["ui_dim"], d["up_dim"], PARAM_U_DIM, d["vi_dim"], d["vp_dim"], PARAM_V_DIM,
                      d["n_moves"], PARAM_EZ_DIM, PARAM_GGCN0_Z_DIM, PARAM_GGCN0_DROP,
                      PARAM_TRANS0_NHEAD, PARAM_TRANS0_Z_DIM, PARAM_TRANS0_DROP, PARAM_DACT_NHEAD,
                      PARAM_DACT_HIDDEN, PARAM_LOSS_Z_DIM, True, True, 1)
    raise ValueError(kind)


def released_checkpoint(kind: str, problem: str):
    path = registry.family(problem).released(kind, problem)
    if path is None:
        raise ValueError(f"no released {kind} checkpoint for {problem}; use --init scratch or a path")
    return path


def trainable_patterns(spec: str, kind: str, problem: str) -> typing.Optional[typing.Tuple[str, ...]]:
    """--train-only: 'all' -> None (train everything); 'adapter' -> the problem's declared
    adapter prefixes; otherwise a comma-separated list of name prefixes or globs."""
    if spec in ("", "all"):
        return None
    if spec == "adapter":
        return tuple(p + "*" for p in registry.family(problem).ADAPTER_PREFIXES[kind])
    return tuple(s if any(c in s for c in "*?[") else s + "*" for s in spec.split(","))


def apply_trainable(model, patterns) -> typing.Tuple[int, int]:
    """Freeze every parameter whose name matches none of the patterns. Returns (trainable, total)."""
    total = trainable = 0
    for name, p in model.named_parameters():
        keep = patterns is None or any(fnmatch.fnmatchcase(name, pat) for pat in patterns)
        p.requires_grad_(keep)
        total += p.numel()
        trainable += p.numel() if keep else 0
    if patterns is not None and trainable == 0:
        raise ValueError(f"--train-only {patterns} matches no parameter")
    if patterns is not None:
        _pin_frozen_norms(model)
    return trainable, total


def _pin_frozen_norms(model) -> None:
    """Keep batch-norm layers whose parameters are all frozen in eval mode, so a frozen trunk
    neither updates its running statistics nor normalises with batch statistics."""
    import torch as th
    for mod in model.modules():
        if isinstance(mod, th.nn.modules.batchnorm._BatchNorm) and not any(q.requires_grad for q in mod.parameters()):
            mod.train = (lambda m: (lambda mode=True: th.nn.Module.train(m, False)))(mod)
            th.nn.Module.train(mod, False)
