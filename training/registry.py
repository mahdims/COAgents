"""Problem registry: maps --problem to the family module that knows that problem.

A family module (training/<family>/family.py) is imported only when one of its
problems is asked for, so a problem's dependencies are never loaded for another.
It provides:

    PROBLEMS                       problem names it serves
    adapter(problem)               the corpus adapter (instance, encode, block, concat, decisions, ...)
    add_gen_args(parser)           its own gen_data options
    make_record(args, adapter, seed, name) -> corpus.InstanceRecord
    instance_name(problem, args, seed) -> str
    model_dims(problem)            {"ui_dim", "up_dim", "vi_dim", "vp_dim", "n_moves"}
    released(kind, problem)        path of a released checkpoint directory, or None
    ADAPTER_PREFIXES               {kind: parameter-name prefixes trained by --train-only adapter}

To add a problem: write training/<family>/family.py and add its names below.
"""
import importlib

FAMILIES = {
    "cvrp": "training.vrp.family",
    "vrptw": "training.vrp.family",
    "jssp": "training.jssp.family",
}


def names():
    return sorted(FAMILIES)


def family(problem: str):
    if problem not in FAMILIES:
        raise ValueError(f"unknown problem {problem!r}; known: {', '.join(names())}")
    try:
        return importlib.import_module(FAMILIES[problem])
    except ModuleNotFoundError as e:
        if e.name and FAMILIES[problem].startswith(e.name):
            raise ValueError(f"problem {problem!r} is registered but {FAMILIES[problem]} is not written yet") from e
        raise
