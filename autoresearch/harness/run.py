"""One solver run under the run contract, timed and checked from outside.

The solver starts in a fresh directory that holds only the instance (renamed to
instance.txt), with fresh HOME, cache and temp directories and one thread per library.
The harness polls <workdir>/out/incumbent.json, stamps each new version with its own
clock, checks it with the independent checker, and kills the process tree at the budget.

Budget modes:
  cpu   CPU time of the process tree (Mac, shared machine); wall clock kill at
        WALL_FACTOR x budget as a backstop.
  wall  wall clock from process start (Fir, scheduler-pinned cores).
"""
import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import typing

import psutil

from autoresearch.harness import checker

POLL = 0.1
WALL_FACTOR = 3.0
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


# One process table shared by all worker threads. psutil's own children() scans /proc
# in every thread, which crashed in its C extension with 62 threads on a 192-core node
# (Fir, psutil 7.2.2) and costs a full scan per poll per run.
_PS_LOCK = threading.Lock()
_PS_TABLE = {"t": 0.0, "children": {}}


def _children_map() -> dict:
    with _PS_LOCK:
        now = time.time()
        if now - _PS_TABLE["t"] >= POLL / 2:
            kids = {}
            for pid, ppid in _pid_ppid():
                kids.setdefault(ppid, []).append(pid)
            _PS_TABLE.update(t=now, children=kids)
        return _PS_TABLE["children"]


LINUX = os.path.isdir("/proc/self/task")
ProcErrors = (psutil.Error, OSError, ValueError, IndexError)


class _Times(typing.NamedTuple):
    user: float
    system: float
    children_user: float
    children_system: float


class _Mem(typing.NamedTuple):
    rss: int


class LinuxProc:
    """The few psutil.Process methods the harness uses, read from /proc. psutil 7.2.2 (the
    only build on Fir) aborts the interpreter when its Process objects are created and
    freed from many threads, even during garbage collection, so on Linux none are made."""
    TICK = os.sysconf("SC_CLK_TCK") if LINUX else 100
    PAGE = os.sysconf("SC_PAGE_SIZE") if LINUX else 4096
    BOOT = None

    def __init__(self, pid: int):
        self.pid = pid
        self.start = self._stat()[19]   # start ticks: identifies this process, not just the pid

    def _stat(self):
        with open(f"/proc/{self.pid}/stat", "rb") as f:
            raw = f.read()
        return raw[raw.rfind(b")") + 2:].split()

    def cpu_times(self):
        r = self._stat()
        return _Times(*(int(x) / self.TICK for x in r[11:15]))

    def memory_info(self):
        return _Mem(int(self._stat()[21]) * self.PAGE)

    def num_threads(self):
        return int(self._stat()[17])

    def create_time(self):
        if LinuxProc.BOOT is None:
            with open("/proc/stat") as f:
                LinuxProc.BOOT = next(int(l.split()[1]) for l in f if l.startswith("btime"))
        return LinuxProc.BOOT + int(self._stat()[19]) / self.TICK

    def environ(self):
        with open(f"/proc/{self.pid}/environ", "rb") as f:
            raw = f.read()
        return dict(kv.decode("utf8", "replace").partition("=")[::2] for kv in raw.split(b"\0") if kv)

    def kill(self):
        # The pid may have been reused since this object was made: kill only if the
        # process still has the same start time.
        if self._stat()[19] != self.start:
            raise ProcessLookupError(self.pid)
        os.kill(self.pid, signal.SIGKILL)


Proc = LinuxProc if LINUX else psutil.Process


def _pid_ppid():
    """(pid, ppid) for every process. On Linux read from /proc directly: psutil 7.2.2's
    process_iter aborted the interpreter ("deallocating None") on Fir compute nodes."""
    if LINUX:
        out = []
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                with open(f"/proc/{name}/stat", "rb") as f:
                    stat = f.read()
            except OSError:
                continue
            # comm can hold spaces and parentheses; fields after the last ")" are fixed.
            rest = stat[stat.rfind(b")") + 2:].split()
            out.append((int(name), int(rest[1])))
        return out
    return [(p.pid, p.info["ppid"]) for p in psutil.process_iter(["ppid"])]


def _tree(proc) -> list:
    kids = _children_map()
    out, todo = [proc], list(kids.get(proc.pid, []))
    while todo:
        pid = todo.pop()
        try:
            out.append(Proc(pid))
        except ProcErrors:
            continue
        todo.extend(kids.get(pid, []))
    return out


def _escaped(t_start: float, home: str, root: typing.Optional[int]) -> list:
    """Processes started during the run, outside its tree, that carry its HOME: work that
    left the process tree (double fork, setsid) and so escapes CPU accounting and the kill.
    The tree is taken from the same fresh snapshot as the scan, so a child started just
    now is not mistaken for an escaped one. root=None: every process counts (after the
    solver's group was killed, anything left with its HOME escaped)."""
    found = []
    with _PS_LOCK:
        snap = _pid_ppid()
    kids = {}
    for pid, ppid in snap:
        kids.setdefault(ppid, []).append(pid)
    inside, todo = set(), [root] if root is not None else []
    while todo:
        pid = todo.pop()
        if pid not in inside:
            inside.add(pid)
            todo.extend(kids.get(pid, []))
    for pid, _ in snap:
        if pid in inside:
            continue
        try:
            if os.stat(f"/proc/{pid}").st_uid != os.getuid():   # only our own processes
                continue
        except OSError:
            pass   # no /proc (Mac): check below
        try:
            p = Proc(pid)
            if p.create_time() < t_start - 1:
                continue
            if p.environ().get("HOME") == home:
                found.append(p)
        except ProcErrors:
            pass
    return found


def _usage(procs) -> typing.Tuple[float, float, int]:
    cpu = rss = 0.0
    threads = 0
    for p in procs:
        try:
            t = p.cpu_times()
            cpu += t.user + t.system + t.children_user + t.children_system
            rss += p.memory_info().rss
            threads += p.num_threads()
        except ProcErrors:
            pass
    return cpu, rss, threads


def run_one(cmd_fn: typing.Callable[[str, str, int, float], typing.List[str]], instance_path: str,
            seed: int, budget: float, mode: str = "cpu", scratch: typing.Optional[str] = None,
            keep: bool = False, extra_env: typing.Optional[dict] = None, core: typing.Optional[int] = None) -> dict:
    """cmd_fn(instance_file, out_dir, seed, budget) -> argv. Returns a result record."""
    inst = checker.parse(instance_path)
    work = tempfile.mkdtemp(prefix="arun_", dir=scratch)
    out = os.path.join(work, "out")
    home = os.path.join(work, "home")
    for d in (out, home, os.path.join(home, "cache"), os.path.join(home, "tmp")):
        os.makedirs(d)
    inst_file = os.path.join(work, "instance.txt")
    shutil.copyfile(instance_path, inst_file)

    env = {k: v for k, v in os.environ.items() if k in ("PATH", "LANG", "LC_ALL", "USER", "LOGNAME", "SHELL")}
    env.update({k: "1" for k in THREAD_ENV})
    env.update({"HOME": home, "XDG_CACHE_HOME": os.path.join(home, "cache"), "TMPDIR": os.path.join(home, "tmp"),
                "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": str(seed % 4294967295)})
    if mode == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if extra_env:
        env.update(extra_env)

    argv = cmd_fn(inst_file, out, seed, budget)
    if core is not None:   # pin the whole run to one core (Linux): it cannot use more
        argv = ["taskset", "-c", str(core)] + argv
    log = open(os.path.join(work, "solver.log"), "wb")
    t0 = time.monotonic()
    t0_epoch = time.time()
    escaped = {}
    next_scan = 1.0
    proc = subprocess.Popen(argv, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    ps = Proc(proc.pid)
    try:
        # The solver's own start on the kernel's process clock. Escape candidates are
        # compared on the same clock: boot time plus start ticks can be a minute off the
        # wall clock on long-running nodes (seen on Fir), so time.time() would miss them.
        t0_epoch = ps.create_time()
    except ProcErrors:
        pass

    inc_path = os.path.join(out, "incumbent.json")
    last_sig = None
    writes = []            # (budget_clock, wall, cpu, routes)
    peak_rss = 0.0
    max_threads = max_procs = 0
    cpu = wall = 0.0
    killed_by = None

    def poll_incumbent(clock, wall_t, cpu_t):
        nonlocal last_sig
        try:
            st = os.stat(inc_path)
        except FileNotFoundError:
            return
        sig = (st.st_ino, st.st_mtime_ns, st.st_size)
        if sig == last_sig:
            return
        last_sig = sig
        try:
            with open(inc_path) as f:
                doc = json.load(f)
            routes = doc["routes"]
        except (OSError, ValueError, KeyError, TypeError):
            return
        writes.append((clock, wall_t, cpu_t, routes, doc.get("n")))

    while True:
        time.sleep(POLL)
        procs = _tree(ps)
        c, rss, th = _usage(procs)
        # Read the clock after the CPU sample: on a loaded harness the sample can take
        # seconds, and a clock read before it made CPU look larger than wall time.
        wall = time.monotonic() - t0
        cpu = max(cpu, c)
        peak_rss = max(peak_rss, rss)
        max_threads = max(max_threads, th)
        max_procs = max(max_procs, len(procs))
        clock = cpu if mode == "cpu" else wall
        if wall >= next_scan:
            next_scan = wall + 1.0
            for p in _escaped(t0_epoch, home, proc.pid):
                escaped[p.pid] = p
        poll_incumbent(min(clock, budget), wall, cpu)
        if proc.poll() is not None:
            killed_by = "exited"
            break
        if clock >= budget:
            killed_by = "budget"
            break
        if mode == "cpu" and wall >= WALL_FACTOR * budget:
            killed_by = "wall_backstop"
            break
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    for p in _escaped(t0_epoch, home, None):
        escaped[p.pid] = p
    for p in escaped.values():
        try:
            p.kill()
        except ProcErrors:
            pass
    log.close()
    poll_incumbent(min(cpu if mode == "cpu" else wall, budget), wall, cpu)

    curve = []
    n_infeasible = 0
    for (clock, w, c, routes, n) in writes:
        v = checker.check(inst, _ints(routes))
        if not v.feasible:
            n_infeasible += 1
        curve.append({"t": round(clock, 3), "cost": v.cost, "feasible": v.feasible, "n": n})
    final = None
    errors = []
    if writes:
        v = checker.check(inst, _ints(writes[-1][3]))
        final = {"cost": v.cost, "feasible": v.feasible, "routes": v.n_routes}
        errors = v.errors[:5]

    trace = []   # the solver's own list of improvements; used only to check repeatability
    try:
        with open(os.path.join(out, "trace.jsonl")) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    trace.append(round(checker.check(inst, _ints(rec["routes"])).cost, 6))
                except (ValueError, KeyError, TypeError):
                    break
    except OSError:
        pass

    # Self-reported progress (iterations); a diagnostic only, never used in a decision.
    progress = None
    try:
        with open(os.path.join(out, "progress.json")) as f:
            progress = json.load(f)
    except (OSError, ValueError):
        pass

    violations = []
    if killed_by == "wall_backstop":
        violations.append("wall_backstop")
    if mode == "wall" and cpu > wall * 1.05 + 1.0:
        violations.append(f"cpu {cpu:.1f}s > wall {wall:.1f}s on one core")
    if escaped:
        violations.append(f"{len(escaped)} process(es) left the process tree")
    if killed_by == "exited" and proc.returncode != 0:
        violations.append(f"exit {proc.returncode}")

    tail = ""
    if final is None or not final["feasible"] or violations:
        with open(os.path.join(work, "solver.log"), "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 1500))
            tail = f.read().decode("utf8", "replace")
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    return {"final": final, "errors": errors, "curve": curve, "n_writes": len(writes), "trace": trace,
            "progress": progress, "n_infeasible_writes": n_infeasible, "cpu": round(cpu, 2), "wall": round(wall, 2),
            "peak_rss_mb": round(peak_rss / 2 ** 20, 1), "max_threads": max_threads, "max_procs": max_procs,
            "ended": killed_by, "returncode": proc.returncode, "violations": violations, "log_tail": tail,
            "workdir": work if keep else None}


def _ints(routes):
    try:
        return [[int(c) for c in r] for r in routes]
    except (TypeError, ValueError):
        return [[-1]]
