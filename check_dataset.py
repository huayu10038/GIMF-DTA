"""Check the exact KIBA benchmark, then the trusted local feature files."""
from pathlib import Path
import argparse
import hashlib
import json
import pickle

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "data/kiba"
GEO = ROOT / "data/protein_structures/processed/kiba_protein_3d_geometry.pt"
RAW = ("affinities", "drugs.txt", "targets.txt", "train_set.txt", "test_set.txt")
INPUTS = [BASE / n for n in ("drug-drug-sim.txt", "target-target-sim.txt",
          "drug_graph.pt", "target_graph.pt", "drugs_embedding.npy", "targets_embedding.npy")] + [GEO]


def require(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def raw():
    expected = read_json(ROOT / "raw_sha256.json")
    for name in RAW:
        require(digest(BASE / name) == expected[name], f"Unexpected KIBA source: {name}")
    drugs, targets = [read_json(BASE / k) for k in RAW[1:3]]
    with (BASE / "affinities").open("rb") as f:
        y = pickle.load(f, encoding="latin1")
    require((len(drugs), len(targets)) == y.shape == (2111, 229), "Incorrect matrix dimensions")
    require(not np.isinf(y).any() and np.isfinite(y).sum() == 118254, "Incorrect labels")
    require(list(targets)[128] == "P78527" and len(targets["P78527"]) == 4128
            and np.isfinite(y[:, 128]).sum() == 171, "Check P78527")
    folds = read_json(BASE / "train_set.txt") + [read_json(BASE / "test_set.txt")]
    require([len(f) for f in folds] == [19709]*6, "Unexpected fold sizes")
    require(np.array_equal(np.sort(np.concatenate(folds)), np.arange(118254)), "Bad split")
    print("KIBA: 2111 drugs, 229 targets, 118254 labels; train/validation/test 78836/19709/19709")
    return drugs, targets


def finite(a, shape, name):
    a = np.asarray(a)
    require(a.shape == shape and np.isfinite(a).all(), f"Invalid {name}: {a.shape}, expected {shape}")


def graph_check(graphs, ids, width, protein=False):
    require(list(graphs) == list(ids), "Graph ID/order mismatch, width=" + str(width))
    for key, (n, x, edges) in graphs.items():
        require(n > 0 and (not protein or n == len(ids[key])), f"Bad graph size: {key}")
        finite(x, (n, width), key)
        e = np.asarray(edges)
        require(e.ndim == 2 and e.shape[1] == 2 and e.size and e.dtype.kind in "iu"
                and e.min() >= 0 and e.max() < n, f"Invalid edges: {key}")


def sequence_edges(n):
    nodes = np.arange(n, dtype=np.int64)
    edges = np.stack((nodes[:-1], nodes[1:]), axis=1)
    return np.concatenate((np.stack((nodes, nodes), axis=1), edges, edges[:, ::-1]))


def check(data_root=ROOT / "data"):
    drugs, targets = raw()
    base = data_root / "kiba"
    paths = [data_root / p.relative_to(ROOT / "data") for p in INPUTS]
    missing = [str(p) for p in paths if not p.is_file() or not p.stat().st_size]
    if missing:
        raise FileNotFoundError("Missing features:\n" + "\n".join(missing) + "\nSee README.md.")
    if base.resolve() != BASE.resolve():
        for name, reference in (("drugs.txt", drugs), ("targets.txt", targets)):
            require(list(read_json(base / name).items()) == list(reference.items()),
                    f"{name}: external IDs, sequences or order mismatch")
    provenance = base / "targets_embedding.provenance.json"
    if provenance.is_file():
        meta = read_json(provenance)
        require(meta["ids"] == list(targets) and meta["sha256"] == digest(base / "targets_embedding.npy")
                and meta["source"] == digest(BASE / "targets.txt"), "Embedding provenance mismatch")
    import torch
    for name, ids, width, dim in [("drug", drugs, 78, 384), ("target", targets, 54, 768)]:
        n = len(ids)
        sim = base / f"{name}-{name}-sim.txt"
        finite(np.loadtxt(sim, delimiter=","), (n, n), name + " similarity")
        finite(np.load(base / f"{name}s_embedding.npy", allow_pickle=False), (n, dim), name)
        graph = torch.load(base / f"{name}_graph.pt", map_location="cpu", weights_only=False)
        graph_check(graph, ids, width, name == "target")
        if name == "target":
            require(np.array_equal(graph["P78527"][2], sequence_edges(4128)),
                    "Masked protocol requires P78527 sequence edges only")
        del graph
    geo = torch.load(paths[-1], map_location="cpu", weights_only=False)
    require(list(geo) == list(targets), "Geometry ID/order mismatch")
    for key, item in geo.items():
        n = len(targets[key])
        if key == "P78527":
            require(item == {"status": "missing_geometry", "length": 4128},
                    "Expected explicit missing-structure marker for P78527 only")
            continue
        for field, shape in (("pos", (n, 3)), ("geometry_x", (n, 6)),
                             ("coord_mask", (n,)), ("plddt", (n,))):
            finite(item[field], shape, key + ":" + field)
        mask = np.asarray(item["coord_mask"])
        confidence = np.asarray(item["plddt"])
        require(np.isin(mask, [0, 1]).all() and mask.any() and confidence.min() >= 0
                and confidence.max() <= 1, f"Invalid coverage/confidence for {key}")
    print("KIBA-229 masked protocol: 229 graphs; 228 structures; P78527 sequence edges only, no 3D.")
    print("Anonymous matrix row order must also be confirmed from the feature source.")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-only", action="store_true")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    try:
        raw() if args.raw_only else check(args.data_root)
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(str(error))
