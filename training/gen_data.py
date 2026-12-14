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
import json
import os
import signal
import subprocess
import sys
import time

from training import paths, registry
from training.core import corpus

GENERATOR_VERSION = "1"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--problem", choices=registry.names(), required=True)
    p.add_argument("--out", required=True, help="corpus directory")
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--per-shard", type=int, default=20)
    p.add_argument("--seed-base", type=int, required=True)
    p.add_argument("--instance-timeout", type=float, default=600.0,
                   help="seconds; an instance that takes longer is skipped and its stack is printed")
    p.add_argument("--test-hashes", default="", help="JSON list of instance hashes to refuse (overlap check)")
    known, _ = p.parse_known_args()
    fam = registry.family(known.problem)
    fam.add_gen_args(p.add_argument_group(f"{known.problem} options"))
    return p.parse_args(), fam


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=paths.ROOT, text=True).strip()
    except Exception:
        return "unknown"


def test_hashes(path: str):
    if path and os.path.exists(path):
        with open(path) as f:
            return set(json.load(f))
    return set()


def main():
    a, fam = parse_args()
    os.makedirs(a.out, exist_ok=True)
    adapter = fam.adapter(a.problem)
    banned = test_hashes(a.test_hashes)
    records, skipped, t0 = [], [], time.time()
    signal.signal(signal.SIGALRM, _alarm)
    for j in range(a.per_shard):
        seed = a.seed_base + a.shard * a.per_shard + j
        name = fam.instance_name(a.problem, a, seed)
        signal.setitimer(signal.ITIMER_REAL, a.instance_timeout)
        # last resort for a hang inside native code, where the alarm is not delivered
        faulthandler.dump_traceback_later(a.instance_timeout + 120, exit=True)
        try:
            rec = fam.make_record(a, adapter, seed, name, banned)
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


if __name__ == "__main__":
    main()
