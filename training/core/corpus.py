"""Problem-agnostic corpus of search graphs.

A corpus is a directory of HDF5 shards plus `manifest.json`. Each shard holds
instances; each instance holds

- `payload`: the problem module's instance description (bytes),
- `references`: the reference solutions as an int32 matrix [K, L] (problem encoding),
- for every search graph g (group `graphs/<g>`), one row per solution, in creation order:
  `parent` (-1 for a root), `move` (edge type into the node, -1 for a root),
  `dist` (integer distance to the reference, the problem module's default metric; for
  `rollout` graphs the float64 search key),
  `best_move` (default label, or n_moves when there is none), `solution` int32 [n, L]
  (problem encoding), the attribute `kind` ("moves" or "jump"), and optional `extra/*`
  arrays from which label variants are derived (see the problem module).

The core never interprets `payload` or `solution`; the problem adapter does.
"""
import dataclasses
import hashlib
import json
import os
import typing

import h5py
import numpy as np


@dataclasses.dataclass
class Graph:
    kind: str
    parent: np.ndarray
    move: np.ndarray
    dist: np.ndarray
    best_move: np.ndarray
    solution: np.ndarray
    extra: typing.Dict[str, np.ndarray] = dataclasses.field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.parent)


@dataclasses.dataclass
class InstanceRecord:
    name: str
    payload: bytes
    references: np.ndarray
    graphs: typing.List[Graph]
    meta: typing.Dict[str, typing.Any] = dataclasses.field(default_factory=dict)


def write_shard(path: str, records: typing.Sequence[InstanceRecord], attrs: typing.Dict[str, typing.Any]) -> None:
    tmp = path + ".tmp"
    with h5py.File(tmp, "w") as f:
        for k, v in attrs.items():
            f.attrs[k] = json.dumps(v)
        for rec in records:
            g = f.create_group(rec.name)
            g.attrs["meta"] = json.dumps(rec.meta)
            g.create_dataset("payload", data=np.frombuffer(rec.payload, dtype=np.uint8))
            g.create_dataset("references", data=np.asarray(rec.references, dtype=np.int32))
            gg = g.create_group("graphs")
            for i, gr in enumerate(rec.graphs):
                h = gg.create_group(str(i))
                h.attrs["kind"] = gr.kind
                for field in ("parent", "move", "best_move"):
                    h.create_dataset(field, data=np.asarray(getattr(gr, field), dtype=np.int32))
                # integer distances stay int32; float search keys (rollout graphs) keep float64
                d = np.asarray(gr.dist)
                h.create_dataset("dist", data=d.astype(np.float64 if d.dtype.kind == "f" else np.int32))
                h.create_dataset("solution", data=np.asarray(gr.solution, dtype=np.int32), compression="gzip")
                for k, v in gr.extra.items():
                    h.create_dataset("extra/" + k, data=v, compression="gzip")
    os.replace(tmp, path)


def read_shard(path: str) -> typing.List[InstanceRecord]:
    out = []
    with h5py.File(path, "r") as f:
        for name in sorted(f.keys(), key=_natural):
            g = f[name]
            graphs = []
            for key in sorted(g["graphs"].keys(), key=int):
                h = g["graphs"][key]
                extra = {k: h["extra"][k][:] for k in h["extra"].keys()} if "extra" in h else {}
                graphs.append(Graph(h.attrs["kind"], h["parent"][:], h["move"][:], h["dist"][:],
                                    h["best_move"][:], h["solution"][:], extra))
            out.append(InstanceRecord(name, g["payload"][:].tobytes(), g["references"][:], graphs,
                                      json.loads(g.attrs["meta"])))
    return out


def _natural(s: str):
    head = s.rstrip("0123456789")
    tail = s[len(head):]
    return (head, int(tail) if tail else -1)


def file_sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(corpus_dir: str, info: typing.Dict[str, typing.Any]) -> str:
    shards = sorted(p for p in os.listdir(corpus_dir) if p.endswith(".h5"))
    info = dict(info)
    info["shards"] = {p: file_sha1(os.path.join(corpus_dir, p)) for p in shards}
    path = os.path.join(corpus_dir, "manifest.json")
    with open(path, "w") as f:
        json.dump(info, f, indent=1, sort_keys=True)
    return manifest_hash(corpus_dir)


def manifest_hash(corpus_dir: str) -> str:
    with open(os.path.join(corpus_dir, "manifest.json"), "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()[:12]


def list_shards(corpus_dir: str) -> typing.List[str]:
    return sorted(os.path.join(corpus_dir, p) for p in os.listdir(corpus_dir) if p.endswith(".h5"))
