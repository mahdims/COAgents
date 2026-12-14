"""Run arms over an instance set at a tier, compare them paired, decide, and append to
the ledger. The only command a research agent uses to get numbers.

    python -m autoresearch.harness.batch --root <data> --set dev1 --tier T1 \
        --arm base=coagents:<baseline checkout> --arm cand=coagents:<candidate checkout> \
        --idea 0001 --metric gap

Arm specs: coagents:<checkout>  (runs <checkout>/solve.py with the harness's Python)
           coagents:<checkout>?name=value,name=value   (solver options, passed as --opt)
           hgs | alns           (baselines from the harness's own checkout)
           append @<salt> to give an arm its own seeds (A/A calibration only)
The first arm is the baseline of the paired comparison. Candidate checkouts must be
clean (committed) and must not touch protected paths.

--idea 0004 applies to every candidate arm; --idea cand:0004 to one arm (repeatable).
--trade cand:memory=30 declares, before the run, that the idea accepts up to 30 % more
peak memory (the idea card must say so); otherwise the memory margin is 5 %.
--diagnostic runs on a dev set only, writes to diagnostics.jsonl instead of the ledger,
decides nothing and does not count against an idea's retry limit.

What is printed depends on the set's split: per instance for dev, per stratum and the
decision only for holdout.
"""
import argparse
import concurrent.futures as cf
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import uuid

from autoresearch.harness import run as runmod, sets, stats

HARNESS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RULE_VERSION = "mac-0.2"
PROTECTED = ("autoresearch/", "dataset/", "model/cvrp/", "model/vrptw/")
# Frozen weights of other problems (problems/<name>/weights/, repo-layout rule).
PROTECTED_RE = re.compile(r"^problems/[^/]+/weights/")
MIN_EFFECT_PP = 0.15
MARGIN_PP = 0.15
MEMORY_MARGIN = 0.05   # non-inferiority on mean peak memory, unless a trade is declared
RETRY_LIMIT = 3
WARMUP_S = 90   # untimed warm-up run per arm in wall mode (a cold Fir start took 42 s)
# Simplicity (Mahdi, 2026-12-14): performance first, but a small gain does not pay for
# much added code, and a simplification that loses nothing is a keep.
SMALL_GAIN_PP = 0.5        # gains below this are "small"
SMALL_GAIN_MAX_LINES = 30  # net added code lines a small gain may cost before a human call
# Lines a candidate adds that need a human look before any keep: full solver calls,
# extra processes, file or network access outside the working directory. Easy to evade
# on purpose; it catches the obvious cases and makes them visible in the ledger.
AUDIT_PATTERNS = [r"from\s+pyvrp\s+import\s+.*\bsolve\b", r"pyvrp\.solve", r"GeneticAlgorithm",
                  r"\bsubprocess\b", r"os\.fork", r"\bmultiprocessing\b", r"setsid", r"\bglob\b",
                  r"\.sol\b", r"BestObj", r"\bsocket\b", r"urllib|requests\.", r"os\.environ", r"\.\./"]

# Mac tiers, CPU-time budgets in seconds per instance, by N.
TIERS = {
    # T0 runs long enough to reach the first jumps: at 5 s an unseeded solver still
    # looked repeatable, because the global generators are first used there.
    "T0": {"budget": {50: 10, 100: 20}, "seeds": 1, "max_items": 4, "decides": False},
    "T1": {"budget": {50: 10, 100: 20}, "seeds": 1, "max_items": None, "decides": False},
    "T2": {"budget": {50: 30, 100: 60}, "seeds": 2, "max_items": None, "decides": False},
    "T3mac": {"budget": {50: 30, 100: 60}, "seeds": 1, "max_items": None, "decides": True},
    # Fir validation tier: wall-clock budgets (60 s per 100 customers) on dedicated cores
    # of one Slurm allocation, one worker per core. Generated holdout sets only.
    "T3fir": {"budget": {50: 30, 100: 60}, "seeds": 1, "max_items": None, "decides": True},
}


def git(path, *args):
    return subprocess.run(["git", "-C", path, *args], capture_output=True, text=True).stdout.strip()


def parse_opts(text):
    opts = []
    for kv in filter(None, text.split(",")):
        k, eq, v = kv.partition("=")
        if not eq or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
            raise SystemExit(f"bad solver option {kv!r}; use name=value")
        opts.append(f"{k}={v}")
    return opts


def net_code_lines(path, fork):
    """Added minus deleted non-blank, non-comment Python lines outside tests/ and docs/:
    a crude, ungameable-enough proxy for added complexity."""
    net = 0
    for l in git(path, "diff", "-U0", fork, "HEAD", "--", "*.py", ":(exclude)tests", ":(exclude)docs").splitlines():
        if l.startswith(("+++", "---")):
            continue
        body = l[1:].strip()
        if not body or body.startswith("#"):
            continue
        net += 1 if l.startswith("+") else -1 if l.startswith("-") else 0
    return net


def arm_info(spec: str, base_commit: str = None):
    kind, _, path = spec.partition(":")
    if kind == "coagents":
        path = os.path.abspath(path)
        dirty = git(path, "status", "--porcelain", "--untracked-files=no")
        commit = git(path, "rev-parse", "HEAD")
        # The candidate's own changes: from where it branched off the baseline to its head.
        fork = git(path, "merge-base", base_commit, "HEAD") if base_commit else commit
        changed = git(path, "diff", "--name-only", fork, "HEAD").splitlines()
        touched = [f for f in changed if f.startswith(PROTECTED) or PROTECTED_RE.match(f)]
        added = [l[1:] for l in git(path, "diff", "-U0", fork, "HEAD").splitlines()
                 if l.startswith("+") and not l.startswith("+++")]
        flags = sorted({pat for pat in AUDIT_PATTERNS for l in added if re.search(pat, l)})
        return {"audit_flags": flags, "net_code_lines": net_code_lines(path, fork), "kind": kind, "path": path, "commit": commit, "dirty": bool(dirty), "protected_touched": touched,
                "fork_point": fork, "behind_baseline": bool(base_commit) and fork != base_commit,
                "changed_files": changed}
    if kind in ("hgs", "alns"):
        return {"kind": kind, "path": HARNESS, "commit": git(HARNESS, "rev-parse", "HEAD"), "dirty": False,
                "protected_touched": []}
    raise SystemExit(f"unknown arm {spec}")


def export(info, root):
    """Read-only copy of the arm's commit without dataset/ (references and solutions live
    there). Runs use this copy, so the checkout can change during a batch without effect."""
    dest = os.path.join(root, "exports", info["commit"])
    if not os.path.exists(dest):
        tmp = dest + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        arch = subprocess.run(["git", "-C", info["path"], "archive", "--format=tar", info["commit"], "--", ".",
                               ":(exclude)dataset"], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", tmp], input=arch, check=True)
        subprocess.run(["chmod", "-R", "a-w", tmp], check=True)
        os.rename(tmp, dest)
    return dest


def make_cmd(info, problem):
    py = sys.executable
    if info["kind"] == "coagents":
        script = os.path.join(info["run_path"], "solve.py")
    else:
        script = os.path.join(HARNESS, "autoresearch", "harness", "baselines", f"{info['kind']}.py")
    extra = [x for o in info.get("opts", []) for x in ("--opt", o)]
    return lambda f, o, s, b: [py, script, "--instance", f, "--type", problem, "--seed", str(s), "--out", o,
                               "--time-limit", str(b)] + extra


def derive_seed(set_id, item, rep, salt):
    return int(hashlib.sha1(f"{set_id}|{item}|{rep}|{salt}".encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def ledger_attempts(root, idea, tier):
    p = os.path.join(root, "ledger.jsonl")
    if not os.path.exists(p) or not idea:
        return 0
    n = 0
    with open(p) as f:
        for line in f:
            r = json.loads(line)
            # Every run of the idea at the tier counts, whatever its arms are called.
            if r.get("tier") == tier and (r.get("idea") == idea or idea in (r.get("ideas") or {}).values()):
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--tier", required=True, choices=list(TIERS))
    ap.add_argument("--arm", action="append", required=True, help="name=spec; first is the baseline")
    ap.add_argument("--idea", action="append", default=[], help="id, or arm:id; repeatable")
    ap.add_argument("--trade", action="append", default=[], help="arm:memory=PCT, declared in the idea card")
    ap.add_argument("--diagnostic", action="store_true", help="dev only; separate log, decides nothing")
    ap.add_argument("--metric", default="gap", choices=["gap", "pi"], help="declared target metric")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--salt", default="0", help="seed salt; the auditor's re-run uses another")
    ap.add_argument("--mode", default="cpu", choices=["cpu", "wall"])
    ap.add_argument("--scratch", default=None)
    a = ap.parse_args()
    a.root = os.path.abspath(a.root)   # solver processes run in their own directories

    tier = TIERS[a.tier]
    m = sets.load(a.root, a.set)
    split = m["split"]
    items = m["items"][: tier["max_items"]] if tier["max_items"] else m["items"]
    if a.tier == "T0":
        items = ([it for it in m["items"] if it["n"] == 50 and it["problem"] == "cvrp"][:2] +
                 [it for it in m["items"] if it["n"] == 50 and it["problem"] == "vrptw"][:2]) or items
    if split == "holdout" and a.tier not in ("T3mac", "T3fir"):
        raise SystemExit("holdout sets are only run at T3mac or T3fir")
    if split == "dev" and a.tier in ("T3mac", "T3fir"):
        raise SystemExit(f"{a.tier} decisions need a holdout set")
    if a.tier == "T3fir":
        if a.mode != "wall":
            raise SystemExit("T3fir runs in wall mode")
        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        if a.workers >= cores:
            raise SystemExit(f"T3fir needs one core per worker plus one for the harness ({a.workers} workers, {cores} cores)")
        if m["selection"].get("kind") != "generated":
            raise SystemExit("T3fir needs a generated holdout set")
    if a.diagnostic and split != "dev":
        raise SystemExit("diagnostic runs use dev sets only")

    arms = {}
    base_commit = None
    for spec in a.arm:   # protected paths are checked against the first (baseline) arm's commit
        name, _, s = spec.partition("=")
        s, _, arm_salt = s.partition("@")
        s, _, opt_text = s.partition("?")
        arms[name] = arm_info(s, base_commit)
        arms[name]["salt"] = arm_salt
        arms[name]["opts"] = parse_opts(opt_text)
        if base_commit is None and arms[name]["kind"] == "coagents":
            base_commit = arms[name]["commit"]
    for name, info in arms.items():
        if info["dirty"]:
            raise SystemExit(f"arm {name}: checkout has uncommitted changes; commit first")
        if info["protected_touched"]:
            raise SystemExit(f"arm {name}: touches protected paths {info['protected_touched']}; rejected")
    for info in arms.values():
        if info["kind"] == "coagents":
            info["run_path"] = export(info, a.root)
    names = list(arms)
    ideas = {}
    for x in a.idea:
        arm, sep, iid = x.rpartition(":")
        targets = [arm] if sep else names[1:]
        for t in targets:
            if t not in arms or t == names[0]:
                raise SystemExit(f"--idea {x}: no candidate arm {t}")
            ideas[t] = iid
    trades = {}
    for x in a.trade:
        arm, _, kv = x.partition(":")
        k, _, v = kv.partition("=")
        if arm not in arms or k != "memory":
            raise SystemExit(f"--trade {x}: use arm:memory=PCT")
        trades[arm] = float(v) / 100
    if a.tier == "T0":   # repeat every solver arm with the same seeds to catch nondeterminism
        for n in list(names):
            if arms[n]["kind"] == "coagents":
                arms[n + "#dup"] = dict(arms[n])
        names_run = list(arms)
    else:
        names_run = names
    if tier["decides"]:
        for iid in set(ideas.values()):
            k = ledger_attempts(a.root, iid, a.tier)
            if k >= RETRY_LIMIT:
                raise SystemExit(f"idea {iid} already used {k} {a.tier} runs (limit {RETRY_LIMIT})")

    harness_commit = git(HARNESS, "rev-parse", "HEAD")
    run_id = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    out_dir = os.path.join(a.root, "runs", run_id)
    os.makedirs(out_dir)
    jobs = []
    for it in items:
        budget = tier["budget"][it["n"]]
        for rep in range(tier["seeds"]):
            for name in names_run:
                seed = derive_seed(a.set, it["id"], rep, a.salt + arms[name]["salt"])
                jobs.append((it, rep, seed, name, budget))

    if a.mode == "wall":
        # Untimed warm-up: one run per arm on the first item. A cold start on a Fir node
        # (Python, torch and the checkpoints read from network file systems) took 42 s to
        # the first incumbent, against about 4 s warm; in wall mode that is budget.
        with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
            list(ex.map(lambda n: runmod.run_one(make_cmd(arms[n], items[0]["problem"]), items[0]["path"], 1,
                                                 WARMUP_S, "wall", a.scratch), names))
    # Wall mode on Linux: each run is pinned to its own core, and the harness keeps the
    # cores left over. Without pinning, a few runs used more than one core (CPU above wall
    # by about 3 s), which voided a 2,400-run Fir batch.
    cores = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    pin = a.mode == "wall" and len(cores) > a.workers and shutil.which("taskset")
    free_cores = None
    if pin:
        import queue
        free_cores = queue.Queue()
        for c in cores[:a.workers]:
            free_cores.put(c)
        os.sched_setaffinity(0, set(cores[a.workers:]))

    def run_pinned(*args):
        if free_cores is None:
            return runmod.run_one(*args)
        c = free_cores.get()
        try:
            return runmod.run_one(*args, core=c)
        finally:
            free_cores.put(c)

    t_start = time.time()
    raw_path = os.path.join(out_dir, "runs.jsonl")
    results = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex, open(raw_path, "w") as raw:
        futs = {ex.submit(run_pinned, make_cmd(arms[name], it["problem"]), it["path"], seed, budget,
                          a.mode, a.scratch): (it, rep, seed, name, budget) for (it, rep, seed, name, budget) in jobs}
        for k, fut in enumerate(cf.as_completed(futs)):
            it, rep, seed, name, budget = futs[fut]
            r = fut.result()
            fin = r["final"]
            ok = bool(fin and fin["feasible"] and not r["violations"])
            anytime = arms[name]["kind"] != "hgs"   # HGS reports its final solution only
            rec = {"item": it["id"], "stratum": it["stratum"], "rep": rep, "seed": seed, "arm": name,
                   "budget": budget, "ok": ok,
                   "gap": stats.gap_pp(fin["cost"], it["ref"]) if ok else None,
                   "pi": stats.primal_integral_pp(r["curve"], it["ref"], budget) if anytime else None,
                   "progress": r.get("progress"),
                   "first": r["curve"][0]["t"] if r["curve"] else None,
                   **{k2: r[k2] for k2 in ("cpu", "wall", "peak_rss_mb", "max_threads", "max_procs", "n_writes",
                                           "n_infeasible_writes", "trace", "ended", "violations", "errors", "log_tail")},
                   "curve": r["curve"]}
            raw.write(json.dumps(rec) + "\n")
            raw.flush()
            results.append(rec)
            print(f"[{k + 1}/{len(jobs)}] {name} {it['stratum']} {it['id'][:8]} rep{rep} "
                  f"{'ok' if ok else 'FAIL'} cpu={r['cpu']:.1f}", file=sys.stderr, flush=True)

    # Any checkout that moved during the batch makes the run void.
    moved = [n for n in names if arms[n]["kind"] == "coagents" and git(arms[n]["path"], "rev-parse", "HEAD") != arms[n]["commit"]]
    if git(HARNESS, "rev-parse", "HEAD") != harness_commit:
        moved.append("harness")
    dups = [r for r in results if r["arm"].endswith("#dup")]
    results = [r for r in results if not r["arm"].endswith("#dup")]
    summary = summarise(results, items, names, a.metric, tier["decides"], a.tier,
                        {n: arms[n].get("audit_flags", []) for n in names}, trades,
                        {n: arms[n].get("net_code_lines") for n in names})
    for n, c in summary["comparisons"].items():
        c["idea"] = ideas.get(n)
    for n in names:
        # Only pairs where both runs finished cleanly; failures are reported on their own.
        ok_items = {r["item"] for r in results if r["arm"] == n and r["ok"]}
        checks = {d["item"][:8]: same_path(d, results, n) for d in dups
                  if d["arm"] == n + "#dup" and d["ok"] and d["item"] in ok_items}
        nondet = [i for i, v in checks.items() if v is False]
        unchecked = [i for i, v in checks.items() if v is None]
        summary["arms"][n]["nondeterministic_items"] = nondet
        summary["arms"][n]["unchecked_items"] = unchecked
        why = (f"is not repeatable with a fixed seed ({len(nondet)} items)" if nondet else
               f"writes no trace.jsonl, so repeatability cannot be checked ({len(unchecked)} items)" if unchecked else None)
        if why:
            targets = summary["comparisons"].values() if n == names[0] else [summary["comparisons"][n]]
            for c in targets:
                c["decision"] = f"reject: arm {n} {why}"
    if moved:
        for c in summary["comparisons"].values():
            c["decision"] = f"void: checkout moved during the run ({', '.join(moved)})"
    if a.diagnostic:
        for c in summary["comparisons"].values():
            c["decision"] = "diagnostic, not counted: " + c["decision"]
    with open(raw_path, "rb") as f:
        raw_sha = hashlib.sha256(f.read()).hexdigest()
    ledger = {"run_id": run_id, "time": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
              "idea": ",".join(sorted(set(ideas.values()))), "ideas": ideas, "trades": trades,
              "diagnostic": a.diagnostic, "tier": a.tier, "set": a.set, "split": split,
              "manifest_sha": hashlib.sha256(open(os.path.join(a.root, "sets", a.set, "manifest.json"), "rb").read()).hexdigest(),
              "mode": a.mode, "budget": tier["budget"], "seeds_per_item": tier["seeds"], "salt": a.salt,
              "machine": f"{platform.system()}-{platform.machine()}-{os.cpu_count()}cpu", "workers": a.workers,
              "harness_commit": harness_commit, "pinned_cores": bool(pin), "void": bool(moved),
              "harness_dirty": bool(git(HARNESS, "status", "--porcelain", "--untracked-files=no")),
              "arms": {n: {k: v for k, v in arms[n].items() if k not in ("path", "run_path")} for n in names},
              "metric": a.metric, "rule_version": RULE_VERSION, "wall_s": round(time.time() - t_start, 1),
              "attempt": {n: ledger_attempts(a.root, i, a.tier) + 1 for n, i in ideas.items()},
              "summary": summary, "raw": raw_path, "raw_sha256": raw_sha}
    with open(os.path.join(a.root, "diagnostics.jsonl" if a.diagnostic else "ledger.jsonl"), "a") as f:
        f.write(json.dumps(ledger) + "\n")
    report(ledger, results, split, names)


def same_path(dup, results, arm):
    """True if the two runs agree at every improvement both made, from the solver's own
    trace.jsonl. None if there is no trace to compare: the incumbents the harness polls
    can skip improvements, so comparing them gave false alarms (and missed real ones)."""
    orig = next(r for r in results if r["arm"] == arm and r["item"] == dup["item"] and r["rep"] == dup["rep"])
    if not (orig.get("trace") and dup.get("trace")):
        return None
    k = min(len(orig["trace"]), len(dup["trace"]))
    return orig["trace"][:k] == dup["trace"][:k]


def memory_allowance(trade=None):
    """Largest allowed ratio of mean peak memory, candidate over baseline. A declared
    trade is the whole allowance (memory=30 allows x1.30), not added to the margin."""
    return 1 + (trade if trade is not None else MEMORY_MARGIN)


def per_item(results, names, metric, ok_only=True):
    """{item: {arm: mean over reps of metric, or None if any run failed}}"""
    out = {}
    for r in results:
        d = out.setdefault(r["item"], {}).setdefault(r["arm"], [])
        d.append(r[metric] if (r["ok"] or not ok_only) else None)
    agg = {}
    for item, by in out.items():
        agg[item] = {}
        for n in names:
            vals = by.get(n, [])
            agg[item][n] = None if (not vals or any(v is None for v in vals)) else sum(vals) / len(vals)
    return agg


def gap_at(curve, ref, t):
    """Gap of the best feasible incumbent known at clock time t, or None."""
    best = None
    for p in curve:
        if p["t"] <= t and p["feasible"] and (best is None or p["cost"] < best):
            best = p["cost"]
    return None if best is None else stats.gap_pp(best, ref)


def _median(v):
    v = sorted(x for x in v if x is not None)
    return None if not v else (v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2)


def summarise(results, items, names, metric, decides, tier_name, audit=None, trades=None, lines=None):
    audit = audit or {}
    trades = trades or {}
    refs = {it["id"]: it["ref"] for it in items}
    strata = {it["id"]: it["stratum"] for it in items}
    s = {"arms": {}, "comparisons": {}}
    for n in names:
        rs = [r for r in results if r["arm"] == n]
        oks = [r for r in rs if r["ok"]]
        s["arms"][n] = {"runs": len(rs), "failures": len(rs) - len(oks),
                        "mean_gap_pp": _mean([r["gap"] for r in oks]), "mean_pi_pp": _mean([r["pi"] for r in oks]),
                        "mean_peak_rss_mb": _mean([r["peak_rss_mb"] for r in rs]),
                        "violations": sum(1 for r in rs if r["violations"]),
                        # Diagnostics: printed for dev sets, never used in a decision.
                        "iters_per_cpu_s": _mean([r["progress"]["iter"] / r["cpu"] for r in rs
                                                  if r.get("progress") and r["cpu"] > 0]),
                        "median_first_incumbent_s": _median([r["curve"][0]["t"] for r in rs if r["curve"]]),
                        "gap_at_quarter_pp": _mean([gap_at(r["curve"], refs[r["item"]], r["budget"] / 4) for r in rs]),
                        "gap_at_half_pp": _mean([gap_at(r["curve"], refs[r["item"]], r["budget"] / 2) for r in rs])}
        by_stratum = {}
        for r in oks:
            by_stratum.setdefault(r["stratum"], []).append(r["gap"])
        s["arms"][n]["gap_by_stratum"] = {k: _mean(v) for k, v in sorted(by_stratum.items())}
    base = names[0]
    for n in names[1:]:
        comp = paired(results, strata, base, n)
        # Peak memory, paired by item: ratio of means, candidate over baseline.
        mem = per_item(results, [base, n], "peak_rss_mb", ok_only=False)
        mp = [(v[base], v[n]) for v in mem.values() if v[base] and v[n]]
        if mp:
            ratio = sum(y for _, y in mp) / sum(x for x, _ in mp)
            comp["memory"] = {"ratio": ratio, "allowed": memory_allowance(trades.get(n))}
        if s["arms"][base]["failures"] or s["arms"][base]["violations"]:
            # Pairs with a failed baseline run would be dropped, and the candidate judged
            # on a subset it may have chosen; the comparison is void instead.
            comp["decision"] = "void: the baseline arm has failures or violations"
        else:
            comp["net_code_lines"] = (lines or {}).get(n)
            comp["decision"] = decide(comp, s["arms"][n], metric, decides, tier_name, audit.get(n, ()),
                                      comp["net_code_lines"])
        s["comparisons"][n] = comp
    # Candidates against each other: informational, never a decision (pick the better
    # candidate here, then run it alone against the baseline under the keep rule).
    s["cross"] = {f"{x} - {y}": {k: v for k, v in paired(results, strata, y, x).items() if k in ("gap", "pi")}
                  for i, y in enumerate(names[1:]) for x in names[i + 2:]}
    return s


def paired(results, strata, base, n):
    """Paired per-item comparison of arm n against arm base on gap and primal integral,
    plus the paired change in time to first incumbent (median, overall and by stratum)."""
    comp = {}
    for met in ("gap", "pi"):
        pi = per_item(results, [base, n], met)
        pairs = [(it, v[n] - v[base]) for it, v in pi.items() if v[base] is not None and v[n] is not None]
        if len(pairs) < 2:
            comp[met] = None
            continue
        diffs = [d for _, d in pairs]
        mean, lo, hi = stats.bootstrap_ci(diffs, [strata[it] for it, _ in pairs])
        st = {}
        for it, d in pairs:
            st.setdefault(strata[it], []).append(d)
        comp[met] = {"n": len(pairs), "mean": mean, "lo": lo, "hi": hi, "wilcoxon_p": stats.wilcoxon_p(diffs),
                     "wins": sum(d < -1e-9 for d in diffs), "ties": sum(abs(d) <= 1e-9 for d in diffs),
                     "losses": sum(d > 1e-9 for d in diffs),
                     "by_stratum": {k: _mean(v) for k, v in sorted(st.items())}}
    fi = per_item(results, [base, n], "first", ok_only=False)
    fp = [(it, v[n] - v[base], v[base]) for it, v in fi.items() if v[base] is not None and v[n] is not None]
    if fp:
        st = {}
        for it, d, b in fp:
            st.setdefault(strata[it], []).append((d, d / b if b > 0 else None))
        comp["first_incumbent"] = {
            "median_change_s": _median([d for _, d, _ in fp]),
            "by_stratum": {k: {"median_change_s": _median([d for d, _ in v]),
                               "median_change_rel": _median([r for _, r in v])} for k, v in sorted(st.items())}}
    return comp


def decide(comp, arm, metric, decides, tier_name, flags=(), net_lines=None):
    tgt = comp.get(metric)
    other = comp.get("pi" if metric == "gap" else "gap")
    if arm["failures"] or arm["violations"]:
        return "reject: failures or budget violations"
    if tgt is None:
        return "no comparison"
    if tier_name == "T0":
        return "sanity ok"
    if tier_name == "T1":
        return "clear loss" if tgt["lo"] > 0 and tgt["mean"] > 0.5 else "no clear loss"
    mem = comp.get("memory")
    mem_over = mem and mem["ratio"] > mem["allowed"]
    if tier_name == "T2":
        if tgt["mean"] >= 0:
            return "reject"
        return f"go on, but peak memory x{mem['ratio']:.2f} is over the margin" if mem_over else "go on"
    # Holdout keep rule (T3mac, T3fir). Both problems must be on the holdout, whatever
    # the kind of change.
    problems = {k.rstrip("0123456789") for k in tgt["by_stratum"]}
    if problems != {"cvrp", "vrptw"}:
        return f"inconclusive: holdout covers only {sorted(problems)}; rule 5 needs both problems"
    simpler = net_lines is not None and net_lines < 0
    if simpler and tgt["hi"] <= MARGIN_PP and (not other or other["hi"] <= MARGIN_PP) and not mem_over:
        # A simplification only has to lose nothing beyond the margin.
        if flags:
            return f"hold: simplification non-inferior, but the diff needs an audit ({len(flags)} flags)"
        return f"keep: simplification ({net_lines} lines), non-inferior (pending independent re-run)"
    if not (tgt["hi"] < 0 and tgt["mean"] <= -MIN_EFFECT_PP):
        return "inconclusive" if tgt["mean"] < 0 else "reject"
    if other and other["hi"] > MARGIN_PP:
        return "reject: other metric worse beyond margin"
    if mem_over:
        return f"reject: peak memory x{mem['ratio']:.2f}, over the allowed x{mem['allowed']:.2f} (declare a trade in the card)"
    st = tgt["by_stratum"]
    for prob in problems:
        if not any(v < 0 for k, v in st.items() if k.startswith(prob)):
            return f"reject: no gain on {prob} (rule 5)"
    if sum(v < 0 for v in st.values()) * 2 <= len(st):
        return "reject: gain confined to a minority of strata"
    if flags:
        return f"hold: keep rule met, but the diff needs an audit ({len(flags)} flags)"
    if net_lines is not None and tgt["mean"] > -SMALL_GAIN_PP and net_lines > SMALL_GAIN_MAX_LINES:
        return (f"hold: small gain ({tgt['mean']:+.2f} pp) for +{net_lines} code lines; "
                "simplify, or a human decides whether it is worth it")
    return "keep (pending independent re-run)"


def _mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def report(ledger, results, split, names):
    s = ledger["summary"]
    print(f"run {ledger['run_id']}  tier {ledger['tier']}  set {ledger['set']} ({split})  wall {ledger['wall_s']}s")
    for n in names:
        a = s["arms"][n]
        print(f"  arm {n:6s} runs {a['runs']:4d} fail {a['failures']:3d} viol {a['violations']:3d} "
              f"gap {_f(a['mean_gap_pp'])} pp  PI {_f(a['mean_pi_pp'])} pp  rss {_f(a['mean_peak_rss_mb'])} MB")
        print(f"      gap by stratum: " + ", ".join(f"{k} {_f(v)}" for k, v in a["gap_by_stratum"].items()))
        if split == "dev":
            print(f"      iters/CPU-s {_f(a['iters_per_cpu_s'])}  first incumbent {_f(a['median_first_incumbent_s'])} s"
                  f"  gap at T/4 {_f(a['gap_at_quarter_pp'])}  T/2 {_f(a['gap_at_half_pp'])}")
        if a.get("nondeterministic_items"):
            print(f"      NOT REPEATABLE with a fixed seed on: {a['nondeterministic_items']}")
        if a.get("unchecked_items"):
            print(f"      repeatability not checkable (no trace.jsonl) on: {a['unchecked_items']}")
    for n, c in s["comparisons"].items():
        print(f"  {n} - {names[0]} (negative = better)" + (f", idea {c['idea']}" if c.get("idea") else "") + ":")
        for met in ("gap", "pi"):
            x = c.get(met)
            if x:
                print(f"    {met:3s} mean {x['mean']:+.3f} pp  95% CI [{x['lo']:+.3f}, {x['hi']:+.3f}]  "
                      f"W/T/L {x['wins']}/{x['ties']}/{x['losses']}  wilcoxon p {x['wilcoxon_p']:.3f}")
                print("        by stratum: " + ", ".join(f"{k} {v:+.3f}" for k, v in x["by_stratum"].items()))
        if c.get("first_incumbent"):
            f = c["first_incumbent"]
            print(f"    time to first incumbent, paired median change {f['median_change_s']:+.2f} s; by stratum: " +
                  ", ".join(f"{k} {v['median_change_s']:+.2f} s ({_pct(v['median_change_rel'])})" for k, v in f["by_stratum"].items()))
        if c.get("net_code_lines") is not None:
            print(f"    net code lines {c['net_code_lines']:+d}")
        if c.get("memory"):
            print(f"    peak memory x{c['memory']['ratio']:.2f} (allowed x{c['memory']['allowed']:.2f})")
        print(f"    decision: {c['decision']}")
        if ledger["arms"][n].get("audit_flags"):
            print(f"    audit flags in the diff: {ledger['arms'][n]['audit_flags']}")
    for k, c in s.get("cross", {}).items():
        x = c.get("gap")
        if x:
            print(f"  {k} (candidates, informational): gap {x['mean']:+.3f} pp  95% CI [{x['lo']:+.3f}, {x['hi']:+.3f}]")
    if split == "dev":
        print("  per instance (gap pp, seeds averaged):")
        pi = per_item(results, names, "gap")
        for it in sorted(pi):
            print("    " + it[:8] + "  " + "  ".join(f"{n} {_f(pi[it][n])}" for n in names))
    for r in results:
        if not r["ok"]:
            print(f"  FAIL {r['arm']} {r['item'][:8]} rep{r['rep']}: ended={r['ended']} viol={r['violations']} "
                  f"errors={r['errors'][:2]}" + (f"\n    log: {r['log_tail'][-400:]}" if split == "dev" else ""))


def _pct(x):
    return "n/a" if x is None else f"{100 * x:+.0f} %"


def _f(x):
    return "  n/a" if x is None else f"{x:6.3f}"


if __name__ == "__main__":
    main()
