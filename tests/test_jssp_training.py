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


def check_forward(cad, inst, rec) :
    gs = rec.graphs[:2]
    s = cad.concat([cad.block(inst, g.solution, g.parent, g.move) for g in gs])
    keys = [np.where(g.extra["expanded"][:, None], g.extra["key_after_descent"], np.inf) for g in gs]
    dst = np.concatenate([np.where(np.isfinite(k.min(1)), np.rint(k.min(1) * 1e5), 2 ** 40) for k in keys]).astype(np.int64)
    bst = np.concatenate([g.best_move for g in gs]).astype(np.int64)
    batch = Batch(s, dst, bst)
    net = models.build("moves", "jssp") ; net.loss_solutions = True ; net.loss_heuristics = True
    loss = net.forward(MovesTask.to_device(batch, "cpu")).sum() ; loss.backward()
    assert np.isfinite(float(loss))
    net.eval() ; net.loss_solutions = False ; net.loss_heuristics = False
    out = net.forward(MovesTask.to_device(batch, "cpu", with_labels=False))
    assert out.shape[0] == int(np.sum(s.n)) * (1 + cad.n_moves)


if __name__ == "__main__" :
    check_payload()
    check_search()
    (cad, inst, rec) = check_record()
    check_forward(cad, inst, rec)
    print("jssp training: ok")
