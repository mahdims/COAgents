"""Generate one shard of the training corpus.

Each instance i of the shard gets the seed `seed_base + i_global`; everything about it
(instance, HGS run, perturbations, ALNS runs) is derived from that seed, so a shard is
reproducible on its own.

Example (one Slurm array task per shard):
  python -m training.gen_data --problem vrptw --n 100 --out $SCRATCH/corpus/vrptw100_train \
      --shard 0 --per-shard 20 --seed-base 10000000
"""
import argparse
import faulthandler
import signal
import sys
import json
import os
import random
import subprocess
import time

import numpy as np

from training.core import corpus
from training.vrp import common, instances, psg_jump, psg_moves, reference
from training.vrp.adapter import VRPAdapter

GENERATOR_VERSION = "1"
TEST_SETS = ("dataset/MVMoE_data", "dataset/MVMoE_data_50", "dataset/NeuOpt_100", "dataset/NeuOpt_50")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--problem", choices=["vrptw", "cvrp"], required=True)
    p.add_argument("--n", type=int, default=100, help="customers")
    p.add_argument("--out", required=True, help="corpus directory")
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--per-shard", type=int, default=20)
    p.add_argument("--seed-base", type=int, required=True)
    p.add_argument("--hgs-seconds", type=float, default=30.0)
    p.add_argument("--repeats", type=int, default=3, help="perturb-and-improve graphs per gap")
    p.add_argument("--alns-runs", type=int, default=8)
    p.add_argument("--alns-iters", type=int, default=64)
    p.add_argument("--k-refs", type=int, default=4, help="references per instance for the jump target (training uses K=1 unless asked)")
    p.add_argument("--kinds", default="moves,jump")
    p.add_argument("--instance-timeout", type=float, default=600.0,
                   help="seconds; an instance that takes longer is skipped and its stack is printed")
    p.add_argument("--test-hashes", default="", help="JSON list of instance hashes to refuse (overlap check)")
    return p.parse_args()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=common.ROOT, text=True).strip()
    except Exception:
        return "unknown"


def test_hashes(path: str):
    if path and os.path.exists(path):
        with open(path) as f:
            return set(json.load(f))
    return set()


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    kinds = set(a.kinds.split(","))
    adapter = VRPAdapter(a.problem)
    banned = test_hashes(a.test_hashes)
    records, skipped, t0 = [], [], time.time()
    signal.signal(signal.SIGALRM, _alarm)
    for j in range(a.per_shard):
        gid = a.shard * a.per_shard + j
        seed = a.seed_base + gid
        name = f"{a.problem}{a.n}_{seed}"
        inst_np = instances.generate(a.problem, a.n, seed, name)
        h = instances.coordinate_hash(inst_np.xy, inst_np.demand)
        if h in banned:
            raise RuntimeError(f"instance {name} matches a test instance")
        payload = instances.to_text(inst_np).encode()
        inst = adapter.instance(payload)
        rng, np_rng = random.Random(seed), np.random.default_rng(seed)
        ti = time.time()
        signal.setitimer(signal.ITIMER_REAL, a.instance_timeout)
        # last resort for a hang inside native code, where the alarm is not delivered
        faulthandler.dump_traceback_later(a.instance_timeout + 120, exit=True)
        try:
            rec = build_record(a, kinds, adapter, inst, name, payload, seed, h, rng, np_rng, ti)
        except InstanceTimeout:
            print(f"{name}: skipped after {a.instance_timeout:.0f} s", flush=True)
            skipped.append(name)
            continue
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            faulthandler.cancel_dump_traceback_later()
        records.append(rec)
    attrs = {"generator_version": GENERATOR_VERSION, "commit": git_commit(), "args": vars(a), "skipped": skipped}
    path = os.path.join(a.out, f"shard_{a.shard:05d}.h5")
    corpus.write_shard(path, records, attrs)
    print(f"wrote {path} in {time.time() - t0:.0f} s ({len(skipped)} skipped)")


class InstanceTimeout(Exception):
    pass


def _alarm(signum, frame):
    import traceback
    traceback.print_stack(frame, file=sys.stdout)
    raise InstanceTimeout()


def build_record(a, kinds, adapter, inst, name, payload, seed, h, rng, np_rng, ti):
    ref_routes, ref_cost = reference.hgs_routes(inst, a.hgs_seconds, seed % (2 ** 31))
    graphs, meta = [], {"seed": seed, "hash": h, "ref_cost": ref_cost, "hgs_seconds": a.hgs_seconds}
    if "moves" in kinds:
        g, stats = psg_moves.instance_graphs(inst, ref_routes, rng, a.repeats, adapter.encode, a.problem)
        graphs += g
        meta.update(stats)
    refs = psg_jump.reference_set(inst, ref_routes, rng, a.k_refs if "jump" in kinds else 1, adapter.encode, a.problem)
    if "jump" in kinds:
        graphs += psg_jump.instance_chains(inst, ref_routes, rng, np_rng, a.alns_runs, a.alns_iters, adapter.encode, a.problem)
    meta["seconds"] = round(time.time() - ti, 1)
    print(f"{name}: {len(graphs)} graphs, {sum(len(g) for g in graphs)} nodes, {len(refs)} refs, "
          f"{meta['seconds']} s", flush=True)
    return corpus.InstanceRecord(name, payload, refs, graphs, meta)


if __name__ == "__main__":
    main()
