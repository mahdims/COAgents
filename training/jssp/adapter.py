"""Job shop problem module for the training core: corpus records to model inputs.

Features come from the inference adapter (`problems.jssp.adapter.JSSPAdapter.embed`)
and search graphs are replayed through `HistoryHH.update`, as in a search, so the
inputs match what the core sees.

Encodings:
    payload    Taillard text: 'n m', the n x m times, the n x m machines from 1
    solution   machine sequences, flattened (m x n job ids), as `embed(...).t`
"""
import functools
import random
import types
import typing

import numpy as np

from training import paths  # noqa: F401  (puts the inference folders on sys.path)
from datastructures import Sample                               # noqa: E402
from historyHH import HistoryHH                                 # noqa: E402
from problems.jssp.adapter import JSSPAdapter                   # noqa: E402
from problems.jssp.instance import JSSPInstance                 # noqa: E402
from problems.jssp.moves import MOVES                           # noqa: E402
from problems.jssp.schedule import Schedule                     # noqa: E402


def to_payload(inst : JSSPInstance) -> bytes :
    lines = [f"{inst.n} {inst.m}"]
    lines += [" ".join(map(str, row)) for row in np.asarray(inst.times)]
    lines += [" ".join(map(str, row + 1)) for row in np.asarray(inst.machines)]
    return ("\n".join(lines) + "\n").encode()


def from_payload(payload : bytes, name : str = "payload") -> JSSPInstance :
    values = [int(x) for x in payload.decode().split()]
    (n, m) = values[:2]
    assert len(values) == 2 + 2 * n * m , f"payload: expected {2 + 2 * n * m} numbers, found {len(values)}"
    times = np.asarray(values[2 : 2 + n * m]).reshape(n, m)
    machines = np.asarray(values[2 + n * m :]).reshape(n, m) - 1
    return JSSPInstance(times, machines, name=name)


class JSSPCorpusAdapter :
    n_moves = len(MOVES)

    def __init__(self, problem : str = "jssp") -> None :
        assert problem == "jssp"
        self.problem = problem

    # ---- instances -------------------------------------------------------
    @functools.lru_cache(maxsize=64)
    def instance(self, payload : bytes) -> JSSPAdapter :
        """The inference adapter of the instance; it carries the instance."""
        return JSSPAdapter(from_payload(payload))

    # ---- solution encoding ------------------------------------------------
    @staticmethod
    def encode(sol : Schedule) -> np.ndarray :
        return np.asarray(sol.sequence, dtype=np.int32).ravel().copy()

    def decode(self, inst : JSSPAdapter, code : np.ndarray, rng : typing.Optional[ random.Random ] = None) -> Schedule :
        return inst.decode(code, inst.new_solution())

    # ---- model inputs ----------------------------------------------------
    def block(self, inst : JSSPAdapter, codes : np.ndarray, parent : np.ndarray, move : np.ndarray) -> Sample :
        """One search-graph block, replayed through HistoryHH in creation order.
        parent[i] is the index (within this block) of node i's parent, -1 for the root."""
        hist = HistoryHH(verbose=False)
        hist._init_constants(NUMBER_NODES=inst.n_elements, adapter=inst)
        for i in range(len(codes)) :
            emb = inst.embed(self.decode(inst, codes[i]))
            if i == 0 :
                assert parent[0] < 0
                hist.update(-1, self.n_moves, emb)
            else :
                assert 0 <= parent[i] < i , "nodes must come after their parent"
                hist.update(int(parent[i]), int(move[i]), emb)
        return hist[0]

    @staticmethod
    def concat(blocks : typing.Sequence[ Sample ]) -> Sample :
        """Concatenate blocks into one sample (same layout as HistoryHH.sample)."""
        hist = HistoryHH(verbose=False)
        sizes = types.SimpleNamespace(n_moves=blocks[0].s, ui_dim=JSSPAdapter.UI_DIM, up_dim=JSSPAdapter.UP_DIM,
                                      vi_dim=JSSPAdapter.VI_DIM, vp_dim=JSSPAdapter.VP_DIM, code_length=blocks[0].l)
        hist._init_constants(NUMBER_NODES=blocks[0].l, adapter=sizes)
        hist.extend(blocks)
        return hist.sample()

    def decisions(self, inst : JSSPAdapter, code : np.ndarray) -> np.ndarray :
        """Decision matrix [l, l] over operations: 1 where operation a directly precedes
        b on its machine. The job shop jump is a frozen generator, so no task trains on
        it yet; it is here so the jump task's interface is complete."""
        sol = self.decode(inst, code)
        N = inst.n_elements ; out = np.zeros((N, N), dtype=np.float32)
        ops = sol._op_of
        out[ops[:, :-1].ravel(), ops[:, 1:].ravel()] = 1.
        return out
