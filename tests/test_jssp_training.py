"""Job shop training module: payload round trip, rollout records, model inputs,
one forward and backward pass. Run: python tests/test_jssp_training.py"""
import os
import sys
import tempfile
import types

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

import numpy as np

from training import registry, models
from training.core import corpus
from training.core.tasks import MovesTask, Batch
from training.jssp import instances
from training.jssp.adapter import to_payload, from_payload


def check_payload() :
    inst = instances.generate_taillard(7, 4, 10_000_003)
    back = from_payload(to_payload(inst))
    assert (back.times == inst.times).all() and (back.machines == inst.machines).all()


def check_search() :
    # The core's rules: stagnation resets on a new basin minimum, and the best is the
    # lowest search key over every solution, jump landings included
    import random
    from training.jssp import family
    from problems.jssp.adapter import JSSPAdapter
    ad = JSSPAdapter(instances.generate_taillard(8, 5, instances.SPLITS["train"] + 1))
    (basins, sources, best) = family.search(ad, 300, random.Random(1))
    keys = [ad.search_key(s) for b in basins for (s, _, _) in b]
    assert ad.search_key(best) == min(keys)
    for b in basins[:-1] :
        k = [ad.search_key(s) for (s, _, _) in b] ; low = k[0] ; since = 0
        for x in k[1:] :
            if x < low : low = x ; since = 0
            else : since += 1
        assert since == family.STAGNATION or len(b) == family.BASIN_CAP , (since, len(b))


def check_record() :
    fam = registry.family("jssp") ; cad = fam.adapter("jssp")
    a = types.SimpleNamespace(n=8, m=5, run_moves=120, states=3, expand=2)
    try :
        fam.make_record(a, cad, instances.SPLITS["dev"], "dev", frozenset())
        raise AssertionError("a dev seed was accepted")
    except RuntimeError :
        pass
    seed = instances.SPLITS["train"] + 5
    rec = fam.make_record(a, cad, seed, fam.instance_name("jssp", a, seed), frozenset())
    with tempfile.TemporaryDirectory() as d :
        path = os.path.join(d, "shard.h5")
        corpus.write_shard(path, [rec], {})
        (rec,) = corpus.read_shard(path)
    assert 1 <= len(rec.graphs) <= 3
    inst = cad.instance(rec.payload)
    for g in rec.graphs :
        assert g.kind == "rollout" and g.extra["expanded"].sum() >= 1
        ex = g.extra["expanded"]
        assert np.isfinite(g.extra["key_after_descent"][ex]).all()
        # descent never ends above the move's own result
        assert (g.extra["key_after_descent"][ex] <= g.extra["key_after_move"][ex] + 1e-9).all()
        # every stored code is a valid schedule
        for code in g.solution : cad.decode(inst, code)
    assert cad.decisions(inst, rec.references[0]).sum() == inst.instance.m * (inst.instance.n - 1)
    return cad, inst, rec


def check_forward(cad) :
    # an 8x5 instance is solved to its lower bound, so no move beats the sweep: use 10x10
    fam = registry.family("jssp")
    a = types.SimpleNamespace(n=10, m=10, run_moves=120, states=3, expand=2)
    seed = instances.SPLITS["train"] + 5
    rec = fam.make_record(a, cad, seed, fam.instance_name("jssp", a, seed), frozenset())
    # labels as training builds them: rollout_view over expanded solutions only (rollout_children)
    from training.core import sampling
    task = MovesTask(cad)
    children = [sampling.children_lists(g) for g in rec.graphs]
    batch = None
    for k in range(50) :
        batch = task.sample_one(rec, children, np.random.default_rng(k))
        if batch is not None : break
    assert batch is not None, "no labelled rollout block"
    # the positive nodes carry a qualifying move
    pos = batch.g_dst == batch.g_dst.min()
    assert (batch.m_bst[pos] < cad.n_moves).all()
    net = models.build("moves", "jssp") ; net.loss_solutions = True ; net.loss_heuristics = True
    loss = task.loss(net, batch, "cpu") ; loss.backward()
    assert np.isfinite(float(loss))
    net.eval() ; net.loss_solutions = False ; net.loss_heuristics = False
    out = net.forward(MovesTask.to_device(batch, "cpu", with_labels=False))
    assert out.shape[0] == int(np.sum(batch.sample.n)) * (1 + cad.n_moves)


if __name__ == "__main__" :
    check_payload()
    check_search()
    (cad, inst, rec) = check_record()
    check_forward(cad)
    print("jssp training: ok")
