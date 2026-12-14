"""Frozen SLIM pointer network (Corsini et al., "Self-Labeling the Job Shop
Scheduling Problem", NeurIPS 2024), used as a schedule generator.

The network, features and decoding state follow the authors' code
(github.com/AndreaCorsini1/SelfLabelingJobShop: PointerNet.py, inout.py,
sampling.py), ported here so the job shop module depends only on this
repository. The weights in problems/jssp/weights/slim_ptrnet_b256.pt are the
authors' PtrNet-B256 checkpoint, stored as plain state dicts.

Added here: decoding can start from a forced prefix of dispatching decisions
(anchored completion, design section 5), and results come back as machine
sequences of job ids, the form problems/jssp/schedule.py uses.
"""
import os
import typing

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

from problems.jssp.instance import JSSPInstance

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "slim_ptrnet_b256.pt")


class GATEncoder(torch.nn.Module) :
    """Two GATv2 layers over the disjunctive graph; output is features plus embedding."""
    def __init__(self, input_size : int, hidden_size : int = 64, embed_size : int = 128, n_heads : int = 3, leaky_slope : float = 0.15) :
        super().__init__()
        self.embedding1 = GATv2Conv(in_channels=input_size, out_channels=hidden_size, dropout=0, heads=n_heads,
                                    concat=True, add_self_loops=False, negative_slope=leaky_slope)
        self.embedding2 = GATv2Conv(in_channels=hidden_size * n_heads + input_size, out_channels=embed_size, dropout=0,
                                    heads=n_heads, concat=False, add_self_loops=False, negative_slope=leaky_slope)
        self.out_size = input_size + embed_size

    def forward(self, x : torch.Tensor, edge_index : torch.Tensor) -> torch.Tensor :
        h1 = torch.relu(self.embedding1(x, edge_index))
        h2 = torch.relu(self.embedding2(torch.cat([x, h1], dim=-1), edge_index))
        return torch.cat([x, h2], dim=-1)


class MHADecoder(torch.nn.Module) :
    """Scores the ready operation of each job from its embedding and the job state."""
    def __init__(self, encoder_size : int, context_size : int, hidden_size : int = 64, mem_size : int = 128,
                 clf_size : int = 128, leaky_slope : float = 0.15, n_heads : int = 3) :
        super().__init__()
        self.linear1 = torch.nn.Linear(context_size, hidden_size * n_heads)
        self.linear2 = torch.nn.Linear(hidden_size * n_heads, mem_size)
        self.self_attn = torch.nn.MultiheadAttention(hidden_size * n_heads, num_heads=n_heads, dropout=0., batch_first=True)
        self.act = torch.nn.LeakyReLU(leaky_slope)
        self.linear3 = torch.nn.Linear(encoder_size + mem_size, clf_size)
        self.linear4 = torch.nn.Linear(clf_size, 1)

    def forward(self, embed_x : torch.Tensor, state : torch.Tensor) -> torch.Tensor :
        x1 = self.linear1(state)
        x2 = torch.relu(self.linear2(x1 + self.self_attn(x1, x1, x1)[0]))
        xx = self.act(self.linear3(torch.concat([embed_x, x2], dim=-1)))
        return self.linear4(xx).squeeze(-1)


def load_slim(path : str = WEIGHTS) -> typing.Tuple[ GATEncoder, MHADecoder ] :
    ck = torch.load(path, map_location="cpu", weights_only=True)
    enc = GATEncoder(**ck["encoder_args"]) ; enc.load_state_dict(ck["encoder"]) ; enc.eval()
    dec = MHADecoder(**ck["decoder_args"]) ; dec.load_state_dict(ck["decoder"]) ; dec.eval()
    return (enc, dec)


def _standardize(x : torch.Tensor, eps : float = 1e-6) -> torch.Tensor :
    return (x - x.mean(dim=0, keepdim=True)) / (x.std(dim=0, keepdim=True) + eps)


def instance_tensors(instance : JSSPInstance) -> dict :
    """Features and disjunctive graph of an instance, as in the authors' inout.py
    (including its double division of the machine-side costs by the maximum)."""
    (n, m) = (instance.n, instance.m)
    costs_t = torch.tensor(instance.times, dtype=torch.float32)
    machines_t = torch.tensor(instance.machines, dtype=torch.long)
    q = torch.tensor([0.25, 0.5, 0.75])
    _max = costs_t.max()
    costs = costs_t / _max
    feat_j = torch.quantile(costs, q, dim=1).T
    _costs = torch.empty((m, n), dtype=torch.float32)
    for i in range(m) : _costs[i] = costs[machines_t == i]
    feat_m = torch.quantile(_costs / _max, q, dim=1).T
    j_sum = costs.sum(dim=1, keepdims=True) ; cumsum = costs.cumsum(dim=1)
    x = torch.cat([feat_j.repeat_interleave(m, 0), feat_m[machines_t.view(-1)], costs.view(-1, 1),
                   (cumsum / j_sum).view(-1, 1), ((j_sum - cumsum + costs) / j_sum).view(-1, 1),
                   (costs.unsqueeze(-1) - feat_j.unsqueeze(1)).view(-1, 3),
                   (costs.unsqueeze(-1) - feat_m[machines_t]).view(-1, 3)], dim=1)
    # Disjunctive graph: job arcs, and both directions between operations sharing a machine
    edges = [(j * m + k, j * m + k + 1) for j in range(n) for k in range(m - 1)]
    for i in range(m) :
        ops = (machines_t == i).view(-1).nonzero().squeeze(-1).tolist()
        for a in range(len(ops) - 1) :
            for b in range(a + 1, len(ops)) :
                edges += [(ops[a], ops[b]), (ops[b], ops[a])]
    return {"j" : n, "m" : m, "x" : _standardize(x), "edge_index" : torch.tensor(edges, dtype=torch.long).t().contiguous(),
            "costs" : costs_t, "machines" : machines_t}


class _States :
    """Parallel partial schedules and the 11 job-state features of the authors' JobShopStates."""
    size = 11

    def __init__(self, ins : dict, bs : int, eps : float = 1e-5) :
        self.n = ins["j"] ; self.m = ins["m"]
        self.machines = ins["machines"].view(-1)
        self.factor = ins["costs"].max()
        self.costs = ins["costs"].view(-1) / self.factor
        self.eps = eps ; self.q = torch.tensor([0.25, 0.5, 0.75]) ; self.bs = bs
        self.idx = torch.arange(bs)
        self.j_st = torch.arange(0, self.n * self.m, self.m)
        self.j_idx = torch.zeros((bs, self.n), dtype=torch.int32)
        self.j_ct = torch.zeros((bs, self.n)) ; self.m_ct = torch.zeros((bs, self.m))

    @property
    def mask(self) -> torch.Tensor :
        return self.j_idx < self.m

    @property
    def ops(self) -> torch.Tensor :
        return self.j_st + (self.j_idx % self.m)

    @property
    def makespan(self) -> torch.Tensor :
        return self.m_ct.max(-1)[0] * self.factor

    def step(self, jobs : torch.Tensor, states : torch.Tensor) -> torch.Tensor :
        ops = self.ops[self.idx, jobs] ; macs = self.machines[ops]
        ct = torch.maximum(self.m_ct[self.idx, macs], self.j_ct[self.idx, jobs]) + self.costs[ops]
        self.m_ct[self.idx, macs] = ct ; self.j_ct[self.idx, jobs] = ct
        self.j_idx[self.idx, jobs] += 1
        job_mac = self.machines[self.ops] ; mac_ct = self.m_ct.gather(1, job_mac)
        curr_ms = self.j_ct.max(-1, keepdim=True)[0] + self.eps
        states[..., 0] = self.j_ct - mac_ct
        q_j = torch.quantile(self.j_ct, self.q, -1).T
        states[..., 1:4] = self.j_ct.unsqueeze(-1) - q_j.unsqueeze(1)
        states[..., 4] = self.j_ct - self.j_ct.mean(-1, keepdim=True)
        states[..., 5] = self.j_ct / curr_ms
        q_m = torch.quantile(self.m_ct, self.q, -1).T
        states[..., 6:9] = mac_ct.unsqueeze(-1) - q_m.unsqueeze(1)
        states[..., 9] = mac_ct - self.m_ct.mean(-1, keepdim=True)
        states[..., 10] = mac_ct / curr_ms
        return self.mask.to(torch.float32)


class SLIMGenerator :
    """Schedules from the frozen SLIM network for one instance.

    generate(bs, prefix=None, greedy=False, generator=None) returns machine
    sequences (bs, m, n) of job ids. prefix is a list of job ids: the first
    dispatching decisions, forced in every sample (anchored completion).
    """

    def __init__(self, instance : JSSPInstance, networks : typing.Optional[ typing.Tuple[ GATEncoder, MHADecoder ] ] = None) -> None :
        self.instance = instance
        (self.enc, self.dec) = networks if networks is not None else load_slim()
        self.ins = instance_tensors(instance)
        with torch.no_grad() :
            self.embed = self.enc(self.ins["x"], edge_index=self.ins["edge_index"])

    @torch.no_grad()
    def generate(self, bs : int, prefix : typing.Sequence[ int ] = (), greedy : bool = False,
                 generator : typing.Optional[ torch.Generator ] = None) -> np.ndarray :
        (n, m) = (self.ins["j"], self.ins["m"])
        machines = self.ins["machines"].view(-1)
        sols = -torch.ones((bs, m, n), dtype=torch.long) ; m_idx = torch.zeros((bs, m), dtype=torch.long)
        idx = torch.arange(bs)
        st = _States(self.ins, bs) ; state = torch.zeros((bs, n, _States.size)) ; mask = st.mask.to(torch.float32)
        for step in range(n * m) :
            ops = st.ops
            if step < len(prefix) :
                jobs = torch.full((bs,), int(prefix[step]), dtype=torch.long)
            elif step == n * m - 1 :
                jobs = mask.argmax(-1)
            else :
                logits = self.dec(self.embed[ops], state) + mask.log()
                if greedy : jobs = logits.max(1)[1]
                else      : jobs = F.softmax(logits, -1).multinomial(1, replacement=False, generator=generator).squeeze(1)
            s_ops = ops[idx, jobs] ; mac = machines[s_ops]
            sols[idx, mac, m_idx[idx, mac]] = s_ops ; m_idx[idx, mac] += 1
            mask = st.step(jobs, state)
        return (sols // m).numpy().astype(np.int32)


def dispatch_order(schedule) -> typing.List[ int ] :
    """The schedule's operations as a dispatching sequence of job ids: a
    topological order of its graph (job and machine arcs), earliest start first,
    ties by job. Replayed, it rebuilds the schedule's machine orders. Plain
    sorting by start time is not enough: with a zero-duration operation, a
    machine successor can start at the same time as its predecessor."""
    import heapq
    inst = schedule.instance ; m = inst.m ; N = inst.n * m
    machine_next = schedule._machine_next
    indegree = np.zeros(N, dtype=np.int64)
    indegree[np.arange(N) % m != 0] += 1
    indegree[machine_next[machine_next >= 0]] += 1
    ready = [(int(schedule.head[o]), o // m, o) for o in np.flatnonzero(indegree == 0).tolist()]
    heapq.heapify(ready) ; jobs = []
    while ready :
        (_, j, o) = heapq.heappop(ready) ; jobs.append(j)
        for nxt in ((o + 1) if o % m != m - 1 else -1, int(machine_next[o])) :
            if nxt >= 0 :
                indegree[nxt] -= 1
                if indegree[nxt] == 0 : heapq.heappush(ready, (int(schedule.head[nxt]), nxt // m, nxt))
    assert len(jobs) == N , "dispatch_order needs an acyclic, evaluated schedule"
    return jobs
