"""Instance sets: selection, manifests and reference costs.

A set is a folder under the data root (outside any candidate checkout) with a
manifest.json and the instance files renamed to their content hash, so the solver
cannot look an instance up by name. References live only in the manifest.

    python -m autoresearch.harness.sets bundled --root <data> --set dev --split dev \
        --per-stratum 6 --offset 0

Bundled instances are picked by the SHA-1 of "<folder>/<name>", so dev and holdout
slices are disjoint by construction (different offsets into the same order).
"""
import argparse
import hashlib
import json
import os
import shutil

from autoresearch.harness import checker

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BUNDLED = {  # folder -> (problem, n)
    "MVMoE_data_50": ("vrptw", 50), "MVMoE_data": ("vrptw", 100),
    "NeuOpt_50": ("cvrp", 50), "NeuOpt_100": ("cvrp", 100),
}


def file_hash(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def bundled(root: str, set_id: str, split: str, per_stratum: int, offset: int, folders=None) -> str:
    dest = os.path.join(root, "sets", set_id)
    if os.path.exists(dest):
        raise SystemExit(f"{dest} exists; sets are immutable")
    os.makedirs(dest)
    items = []
    for folder in folders or BUNDLED:
        problem, n = BUNDLED[folder]
        src = os.path.join(REPO, "dataset", folder)
        best = json.load(open(os.path.join(src, "BestObj.json")))
        names = sorted(best, key=lambda nm: hashlib.sha1(f"{folder}/{nm}".encode()).hexdigest())
        picked = names[offset: offset + per_stratum]
        if len(picked) < per_stratum:
            shutil.rmtree(dest)
            raise SystemExit(f"{folder}: only {len(picked)} instances at offset {offset} (asked {per_stratum})")
        for nm in picked:
            txt = os.path.join(src, f"{nm}.txt")
            inst = checker.parse(txt)
            ref = best[nm]["cost"]
            sol = os.path.join(src, f"{nm}.sol")
            if os.path.exists(sol):   # recompute the reference with our own checker
                v = checker.check(inst, checker.read_sol(sol))
                if v.feasible:
                    ref = v.cost
            h = file_hash(txt)
            shutil.copyfile(txt, os.path.join(dest, f"{h[:16]}.txt"))
            items.append({"id": h[:16], "file": f"{h[:16]}.txt", "sha256": h, "problem": problem, "n": n,
                          "stratum": f"{problem}{n}", "source": f"{folder}/{nm}", "ref": ref, "ref_kind": "bundled HGS"})
    manifest = {"set": set_id, "split": split, "items": items,
                "selection": {"kind": "bundled", "per_stratum": per_stratum, "offset": offset}}
    with open(os.path.join(dest, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return dest


def load(root: str, set_id: str) -> dict:
    d = os.path.join(root, "sets", set_id)
    m = json.load(open(os.path.join(d, "manifest.json")))
    for it in m["items"]:
        path = os.path.join(d, it["file"])
        if file_hash(path) != it["sha256"]:
            raise SystemExit(f"hash mismatch for {path}: the set was modified")
        it["path"] = path
    return m


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bundled")
    b.add_argument("--root", required=True)
    b.add_argument("--set", required=True)
    b.add_argument("--split", required=True, choices=["dev", "holdout"])
    b.add_argument("--per-stratum", type=int, required=True)
    b.add_argument("--offset", type=int, default=0)
    b.add_argument("--folders", nargs="*")
    a = p.parse_args()
    print(bundled(a.root, a.set, a.split, a.per_stratum, a.offset, a.folders))


if __name__ == "__main__":
    main()
