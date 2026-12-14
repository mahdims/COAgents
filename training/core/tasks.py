"""The two training tasks: node and move selection (`moves`) and jump (`jump`).

A task turns corpus records into batches (on the CPU, in data-loader workers), and
batches into a loss and into evaluation counts (on the device). Problem-specific
work (decoding solutions, features, decision matrices) goes through the adapter.
"""
import dataclasses
import typing

import numpy as np
import torch as th

from training.core import rollout, sampling
from training.core.corpus import InstanceRecord


@dataclasses.dataclass
class Batch:
    sample: typing.Any                 # datastructures.Sample with numpy fields
    g_dst: np.ndarray                  # moves: distance per solution
    m_bst: np.ndarray                  # moves: best-move label per solution
    refs: typing.Optional[np.ndarray] = None       # jump: reference decision matrices [R, l*l]
    ref_ptr: typing.Optional[np.ndarray] = None    # jump: per solution, [start, end) into refs
    inputs: typing.Optional[np.ndarray] = None     # jump: decision matrices of the input solutions (baseline)


def rollout_view(g, n_moves: int) -> typing.Tuple[np.ndarray, np.ndarray]:
    """Node and move labels from a rollout graph (training/core/rollout.py). Only expanded
    solutions enter a block (see rollout_children), so every label in it is real. The positive
    node is the one whose best qualifying move (rollout.best_moves) reaches the lowest key after
    the move and one sweep; keys become integer ranks, since the loss only compares them with the
    block minimum. Solutions without a qualifying move rank last."""
    best, value = rollout.best_moves(g.extra, g.dist, n_moves)
    finite = np.isfinite(value)
    rank = np.zeros(len(value), np.int64)
    if finite.any():
        _, inv = np.unique(value[finite], return_inverse=True)
        rank[finite] = inv
        rank[~finite] = inv.max() + 1
    return rank, best


def rollout_children(g, children):
    """Children lists restricted to expanded solutions, so sub-graphs stay inside the labelled set."""
    ex = g.extra["expanded"].astype(bool)
    return [[c for c in ch if ex[c]] if ex[i] else [] for i, ch in enumerate(children)]


class MovesTask:
    """Node and move selection.

    Label variants (for the label-fidelity check): `metric` picks what "closest to the
    reference" means for the node label and the best move: a stored distance
    ("directed", "undirected"), the objective ("cost"), or the problem module's default;
    `keep_node_ties` keeps blocks whose closest node is not unique.
    """
    name = "moves"

    def __init__(self, adapter, metric: str = "default", keep_node_ties: bool = True):
        self.adapter = adapter
        self.n_moves = adapter.n_moves
        self.metric = metric
        self.keep_node_ties = keep_node_ties

    def labels(self, g) -> typing.Tuple[np.ndarray, np.ndarray]:
        if g.kind == "rollout":
            return rollout_view(g, self.n_moves)
        if self.metric == "default" or not g.extra:
            return g.dist, g.best_move
        if self.metric == "cost":
            # closest = lowest objective; best move = largest improvement (integer units of 1e-5)
            c = g.extra["cost"]
            od = np.where(g.extra["out_dist_directed"] >= 0,
                          np.rint((c[:, None] + g.extra["out_cost_delta"]) * 1e5), -1).astype(np.int64)
            return np.rint(c * 1e5).astype(np.int64), sampling.best_from_outcomes(od, self.n_moves)
        return g.extra["dist_" + self.metric], sampling.best_from_outcomes(g.extra["out_dist_" + self.metric], self.n_moves)

    def sample_one(self, rec: InstanceRecord, children, rng: np.random.Generator) -> typing.Optional[Batch]:
        """One training sample: sub-graphs of different search graphs of one instance."""
        inst = self.adapter.instance(rec.payload)
        graphs = [i for i, g in enumerate(rec.graphs) if g.kind in ("moves", "rollout")]
        if not graphs:
            return None
        rng.shuffle(graphs)
        k_max = int(rng.integers(1, min(sampling.MAX_SUBGRAPHS, len(graphs)) + 1))
        blocks, dst, bst, total = [], [], [], 0
        for gi in graphs:
            if len(blocks) >= k_max:
                break
            g = rec.graphs[gi]
            dist, best = self.labels(g)
            ch = rollout_children(g, children[gi]) if g.kind == "rollout" else children[gi]
            nodes = sampling.labelled_subgraph(dist, best, ch, rng, self.n_moves, self.keep_node_ties)
            if nodes is None or total + len(nodes) > sampling.MAX_SAMPLE_NODES:
                continue
            blocks.append(self.adapter.block(inst, g.solution[nodes], sampling.local_parents(g, nodes), g.move[nodes]))
            dst.append(dist[nodes]); bst.append(best[nodes]); total += len(nodes)
        if not blocks:
            return None
        return Batch(self.adapter.concat(blocks), np.concatenate(dst).astype(np.int64),
                     np.concatenate(bst).astype(np.int64))

    # ---- device side -------------------------------------------------------
    @staticmethod
    def to_device(batch: Batch, device, with_labels: bool = True):
        s = batch.sample
        from datastructures import Sample  # noqa: E402
        return Sample(n=th.from_numpy(np.asarray(s.n)).to(device), m=th.from_numpy(np.asarray(s.m)).to(device),
                      l=th.from_numpy(np.asarray(s.l)).to(device), s=s.s, u_dim=s.u_dim, v_dim=s.v_dim,
                      u=th.from_numpy(s.u).to(device), v=th.from_numpy(s.v).to(device),
                      e=th.from_numpy(s.e.astype(np.int64)).to(device), i_ptr=None, n_arr=None,
                      g_dst=th.from_numpy(batch.g_dst).to(device) if with_labels else None,
                      m_bst=th.from_numpy(batch.m_bst).to(device) if with_labels else None)

    def loss(self, model, batch: Batch, device) -> th.Tensor:
        model.loss_solutions = True ; model.loss_heuristics = True
        return model.forward(self.to_device(batch, device)).sum()

    @th.no_grad()
    def evaluate(self, model, batch: Batch, device) -> typing.Dict[str, float]:
        """Decisions of the inference path (no labels) against the labels, per block,
        plus the training loss and trivial baselines."""
        was = model.training
        model.eval()
        model.loss_solutions = False ; model.loss_heuristics = False
        out = model.forward(self.to_device(batch, device, with_labels=False)).flatten().cpu().numpy()
        model.loss_layer.train()          # training loss formula, dropout off elsewhere
        model.loss_solutions = True ; model.loss_heuristics = True
        loss = float(model.forward(self.to_device(batch, device)).sum())
        model.train(was)
        return self.score(out, batch, loss)

    def score(self, out: np.ndarray, batch: Batch, loss: float) -> typing.Dict[str, float]:
        s = batch.sample
        n = np.asarray(s.n); S = int(n.sum())
        p_node, p_move = out[:S], out[S:].reshape(S, self.n_moves).copy()
        e = np.asarray(s.e)
        p_move[e[:, 0], e[:, 2]] = 0.0     # moves already applied from a node (predictMove mask)
        cost = s.u[:, 0]
        res = dict.fromkeys(("blocks", "node_top1", "move_top1", "move_top3", "joint_top1",
                             "base_node_lowest_cost", "base_node_chance", "base_move_chance"), 0.0)
        res["loss"] = loss
        res["move_label_hist"] = np.zeros(self.n_moves)
        start = 0
        for size in n:
            sl = np.arange(start, start + int(size)); start += int(size)
            d = batch.g_dst[sl]
            pos = set(np.flatnonzero(d == d.min()).tolist())
            labelled = [i for i in pos if batch.m_bst[sl][i] < self.n_moves]
            pi = labelled[0]; m = int(batch.m_bst[sl][pi])
            res["blocks"] += 1
            res["node_top1"] += int(int(np.argmax(p_node[sl])) in pos)
            res["base_node_lowest_cost"] += int(int(np.argmin(cost[sl])) in pos)
            res["base_node_chance"] += len(pos) / len(sl)
            res["base_move_chance"] += 1.0 / self.n_moves
            order = np.argsort(-out[S:].reshape(S, self.n_moves)[sl][pi])
            res["move_top1"] += int(order[0] == m)
            res["move_top3"] += int(m in order[:3])
            res["move_label_hist"][m] += 1
            joint = p_node[sl, None] * p_move[sl]
            jn, jm = np.unravel_index(np.argmax(joint), joint.shape)
            res["joint_top1"] += int(jn in labelled and jm == batch.m_bst[sl][jn])
        return res

    @staticmethod
    def summarise(acc: typing.Dict[str, typing.Any]) -> typing.Dict[str, float]:
        b = max(1, acc["blocks"])
        hist = acc["move_label_hist"]
        out = {k: acc[k] / b for k in ("node_top1", "move_top1", "move_top3", "joint_top1",
                                         "base_node_lowest_cost", "base_node_chance", "base_move_chance")}
        out["base_move_prior"] = float(hist.max() / b)   # most frequent label of this set (optimistic)
        out["loss_per_block"] = acc["loss"] / b
        out["blocks"] = acc["blocks"]
        return out


class JumpTask:
    name = "jump"

    def __init__(self, adapter, k_refs: int = 1):
        self.adapter = adapter
        self.k_refs = k_refs

    def sample_one(self, rec: InstanceRecord, children, rng: np.random.Generator) -> typing.Optional[Batch]:
        inst = self.adapter.instance(rec.payload)
        graphs = [i for i, g in enumerate(rec.graphs) if g.kind == "jump"]
        if not graphs:
            return None
        rng.shuffle(graphs)
        k = int(rng.integers(1, min(sampling.MAX_SUBGRAPHS, len(graphs)) + 1))
        blocks, total, inputs = [], 0, []
        for gi in graphs[:k]:
            g = rec.graphs[gi]
            nodes = sampling.chain_segment(g, rng)
            if total + len(nodes) > sampling.MAX_SAMPLE_NODES:
                break
            blocks.append(self.adapter.block(inst, g.solution[nodes], sampling.local_parents(g, nodes), g.move[nodes]))
            inputs += [self.adapter.decisions(inst, c).ravel() for c in g.solution[nodes]]
            total += len(nodes)
        refs = np.stack([self.adapter.decisions(inst, c).ravel() for c in rec.references[: self.k_refs]]).astype(np.float32)
        return Batch(self.adapter.concat(blocks), np.zeros(0), np.zeros(0), refs,
                     np.asarray([[0, len(refs)]] * total, dtype=np.int64), np.asarray(inputs, dtype=bool))

    @staticmethod
    def logits(model, sample) -> th.Tensor:
        v0, layers = model.forward_backbone(sample)
        return model.forward_rows(v0, layers, list(range(v0.shape[0])))

    def targets(self, logits: th.Tensor, batch: Batch, device) -> th.Tensor:
        """Per solution, the reference closest in L1 to the current prediction."""
        refs = th.from_numpy(batch.refs).to(device)
        p = th.sigmoid(logits.detach())
        out = th.empty_like(p)
        for (a, b) in np.unique(batch.ref_ptr, axis=0):
            rows = th.from_numpy(np.flatnonzero((batch.ref_ptr[:, 0] == a) & (batch.ref_ptr[:, 1] == b))).to(device)
            dist = th.cdist(p[rows], refs[a:b], p=1)
            out[rows] = refs[a:b][dist.argmin(dim=1)]
        return out

    def loss(self, model, batch: Batch, device) -> th.Tensor:
        s = MovesTask.to_device(batch, device, with_labels=False)
        logits = self.logits(model, s)
        return model.loss(logits, self.targets(logits, batch, device))

    @th.no_grad()
    def evaluate(self, model, batch: Batch, device) -> typing.Dict[str, float]:
        was = model.training
        model.eval()
        s = MovesTask.to_device(batch, device, with_labels=False)
        logits = self.logits(model, s)
        t = self.targets(logits, batch, device)
        loss = float(model.loss(logits, t))
        S = logits.shape[0]
        l = int(round(logits.shape[1] ** 0.5))
        p = logits.view(S, l, l)[:, 1:, :]         # customer rows
        tt = t.view(S, l, l)[:, 1:, :]
        hit = tt.gather(2, p.argmax(dim=2, keepdim=True)).mean().item()
        # baseline: keep the input solution (its successor of each customer)
        inp = th.from_numpy(batch.inputs.astype(np.float32)).to(device).view(S, l, l)[:, 1:, :]
        base = tt.gather(2, inp.argmax(dim=2, keepdim=True)).mean().item()
        pred = th.sigmoid(logits) >= 0.5
        tp = (pred & (t > 0.5)).sum().item()
        recall = tp / max(1.0, (t > 0.5).sum().item())
        precision = tp / max(1.0, pred.sum().item())
        model.train(was)
        return {"blocks": len(np.asarray(batch.sample.n)), "solutions": S, "loss": loss * S,
                "succ_top1": hit * S, "base_succ_copy_input": base * S, "recall": recall * S, "precision": precision * S}

    @staticmethod
    def summarise(acc):
        s = max(1, acc["solutions"])
        return {"loss_per_solution": acc["loss"] / s, "succ_top1": acc["succ_top1"] / s,
                "base_succ_copy_input": acc["base_succ_copy_input"] / s,
                "recall@0.5": acc["recall"] / s, "precision@0.5": acc["precision"] / s, "solutions": acc["solutions"]}
