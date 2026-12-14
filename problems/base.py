"""Interface between the problem-independent search core and one problem.

The core (HyperHeuristic, HistoryHH, the moves model) treats a solution as an
opaque object. Everything it needs from the problem goes through an adapter.
Contract details are in docs/ideas/problem-adapter.md.
"""
import abc
import typing


class ProblemAdapter(abc.ABC) :
    """One problem instance, seen from the search core.

    Sizes the core and the history read:
        n_moves      number of low-level moves; the edge id n_moves means "jump"
        ui_dim, up_dim, vi_dim, vp_dim
                     widths of the raw global features, global positional features,
                     raw per-element features and per-element positional features
        n_elements   number of elements per solution (Sample.l)
        code_length  length of the 1-D int32 code a stored solution is kept as (Sample.t)

    The search key is the float32 value embed() writes to Sample.u[0, 0]. The core
    compares, masks and tracks the best solution with it, so it must be tie-free
    where the problem has plateaus. cost() is for reporting only.
    """
    n_moves     : int
    ui_dim      : int
    up_dim      : int
    vi_dim      : int
    vp_dim      : int
    n_elements  : int
    code_length : int

    # Solutions
    @abc.abstractmethod
    def new_solution(self, rng : typing.Optional[ typing.Any ] = None) -> typing.Any :
        """An empty solution bound to the instance; bound to rng if given."""

    @abc.abstractmethod
    def set_rng(self, solution, rng) -> None :
        """Bind a solution to the core's random generator."""

    @abc.abstractmethod
    def copy_into(self, target, source) -> None :
        """Make target a copy of source."""

    @abc.abstractmethod
    def initial_solution(self, solution) -> None :
        """Turn solution, in place, into the starting solution of the search."""

    @abc.abstractmethod
    def warm_start(self, current, seed : int, iterations : int) -> typing.Tuple[ typing.Any, typing.List[ typing.Tuple[ int, typing.Any ] ] ] :
        """Short warm-up search from current, which the core has already stored as
        the root of the first basin. iterations is the core's warm-up budget.

        Returns (best, chain): the best solution found, and the warm-up trajectory
        as an ordered list of (move id, solution). The core stores each chain entry
        as the child of the previous one. current may be modified.
        """

    @abc.abstractmethod
    def apply_move(self, move_id : int, solution) -> None :
        """Apply low-level move move_id to solution, in place."""

    @abc.abstractmethod
    def cost(self, solution) -> float :
        """Objective value, for reporting."""

    @abc.abstractmethod
    def is_feasible(self, solution) -> bool :
        """Whether solution is feasible."""

    @abc.abstractmethod
    def embed(self, solution) :
        """Sample for one solution: u (search key in u[0, 0], problem features in the
        adapter's slots), v, and the code t. See the Sample contract."""

    def search_key(self, solution) -> float :
        """The search key of solution, equal to embed(solution).u[0, 0]. Adapters may
        override it with a cheaper computation that gives the same value."""
        return float(self.embed(solution).u[0, 0])

    @abc.abstractmethod
    def decode(self, code, solution, item_id : typing.Optional[ int ] = None) :
        """Rebuild solution, in place, from a stored code; return it."""

    # Reserved for later changes that alter trajectories (not used by the core yet)
    def cost_scale(self) -> float :
        return 1.

    def loop_defaults(self) -> typing.Dict[ str, int ] :
        return { "stagnation" : 12, "basin_size" : 96, "n_basins" : 32 }


class ProblemModule(abc.ABC) :
    """The jump: how the search leaves a basin. It may hold a trained or frozen
    network. It sees the whole history and returns the next starting solution."""

    def prepare(self) -> None :
        """Called once at the start of a solve, before the warm start."""

    @abc.abstractmethod
    def jump(self, history, best_code, iteration : int, n_jumps : int, rng) -> typing.Tuple[ typing.Any, str ] :
        """Return (solution, kind). best_code is the stored code of the best solution
        found so far; kind names the branch taken, for logging only."""
