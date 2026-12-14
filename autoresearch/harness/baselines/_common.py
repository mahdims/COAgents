"""Shared argument parsing and incumbent writing for the baseline entry points."""
import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(os.path.join(REPO, "problems", "vrp", "heuristics"))


def parse_args(doc):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--instance", required=True)
    p.add_argument("--type", required=True, choices=["cvrp", "vrptw"])
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--out", required=True)
    p.add_argument("--time-limit", required=True, type=float)
    return p.parse_args()


def write_incumbent(out_dir, routes):
    routes = [[int(c) for c in r if int(c) != 0] for r in routes]
    tmp = os.path.join(out_dir, ".incumbent.tmp")
    with open(tmp, "w") as f:
        json.dump({"routes": [r for r in routes if r]}, f)
    os.replace(tmp, os.path.join(out_dir, "incumbent.json"))


def read_instance(path):
    from InstanceReader import InstanceReader
    inst = InstanceReader(os.path.abspath(path))
    inst.setDistanceType(True)
    inst.read()
    return inst
