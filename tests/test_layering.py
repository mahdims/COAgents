"""Layering check: the problem-independent core imports no problem-specific code.

Run from the repository root (standard library only, no torch needed):

    python tests/test_layering.py

The core is the search loop, the history graph, the shared networks, the problem
interface and the problem-independent training code (CORE below). Problem-specific code
is everything under problems/<name>/ and training/<name>/, and the routing modules that
still sit at the top level or in heuristics/ (PROBLEM_MODULES below).

Every import is checked, including those inside functions. Imports the core still has
today are listed in ALLOWED as exact (file, module) pairs. The list may only shrink: the
check fails on a new pair and also on a listed pair that no longer exists, so remove an
entry in the same change that removes the import. See docs/ideas/repo-layout.md.
"""
import ast
import glob
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Problem-independent code, as globs relative to the repository root.
CORE = [
    "core/*.py",
    "model/*.py",
    "problems/base.py",
    "training/core/*.py",
]

# Problem-specific modules imported by flat name (their folders are put on sys.path).
FLAT_PROBLEM_DIRS = ["problems/vrp/heuristics"]
FLAT_PROBLEM_FILES = ["problems/vrp/beamHH.py", "problems/vrp/distoryHH.py"]
# Packages whose sub-packages, except the listed shared ones, are problem-specific.
PROBLEM_PACKAGES = {"problems": {"base"}, "training": {"core", "models"}}

# Imports the core still has. Remove an entry when its import goes.
ALLOWED = {
    ("core/HyperHeuristic.py", "ALNSLocal"),
    ("core/HyperHeuristic.py", "Algorithm"),
    ("core/HyperHeuristic.py", "ParameterReader"),
    ("core/HyperHeuristic.py", "VRPSolution"),
    ("core/HyperHeuristic.py", "beamHH"),
    ("core/HyperHeuristic.py", "distoryHH"),
    ("core/HyperHeuristic.py", "problems.vrp"),
    ("core/historyHH.py", "InstanceReader"),
    ("core/historyHH.py", "VRPSolution"),
    ("core/historyHH.py", "beamHH"),
}


def core_files():
    files = set()
    for pattern in CORE:
        files.update(os.path.relpath(p, REPO) for p in glob.glob(os.path.join(REPO, pattern)))
    return sorted(f.replace(os.sep, "/") for f in files)


def flat_problem_modules():
    names = {os.path.splitext(os.path.basename(f))[0] for f in FLAT_PROBLEM_FILES}
    for d in FLAT_PROBLEM_DIRS:
        names.update(os.path.splitext(os.path.basename(p))[0]
                      for p in glob.glob(os.path.join(REPO, d, "*.py")))
    names.discard("__init__")
    # the folders are packages too ("from heuristics.VRPSolution import ...")
    names.update(os.path.basename(d.rstrip("/")) for d in FLAT_PROBLEM_DIRS)
    return names


def imported_modules(path):
    """Every module an import statement in the file names, at any depth."""
    with open(os.path.join(REPO, path)) as f:
        tree = ast.parse(f.read(), filename=path)
    # package of the file, for relative imports ("from ..vrp import x" in training/core/)
    package = os.path.dirname(path).replace("/", ".").split(".") if os.path.dirname(path) else []
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - (node.level - 1)] if node.level - 1 <= len(package) else []
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module
            if not module:
                continue
            found.add(module)
            # "from problems import vrp" names the sub-package through the alias
            found.update(f"{module}.{alias.name}" for alias in node.names
                         if module.split(".")[0] in PROBLEM_PACKAGES and module.count(".") == 0)
    return found


def problem_specific(module, flat):
    parts = module.split(".")
    if parts[0] in flat:
        return True
    shared = PROBLEM_PACKAGES.get(parts[0])
    return shared is not None and len(parts) > 1 and parts[1] not in shared


def violations():
    flat = flat_problem_modules()
    found = set()
    for path in core_files():
        for module in imported_modules(path):
            if problem_specific(module, flat):
                found.add((path, ".".join(module.split(".")[:2])))
    return found


def main():
    found = violations()
    new = sorted(found - ALLOWED)
    stale = sorted(ALLOWED - found)
    for path, module in new:
        print(f"core file {path} imports problem-specific module {module}")
    for path, module in stale:
        print(f"allow-list entry ({path!r}, {module!r}) no longer occurs; remove it")
    if new or stale:
        return 1
    print(f"layering ok: {len(core_files())} core files, {len(found)} allowed imports left")
    return 0


if __name__ == "__main__":
    sys.exit(main())
