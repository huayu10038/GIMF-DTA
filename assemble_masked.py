"""Explicitly opt into the KIBA-229 protocol with one missing structure."""
import argparse
from pathlib import Path
import shutil
import tempfile

import torch

from check_dataset import BASE, GEO, INPUTS, ROOT, check, digest, raw, read_json, require, sequence_edges

SPECIAL = "P78527"


def assemble(staged, legacy):
    _, targets = raw()
    base = staged / "data/kiba"
    work = staged / "staging_229"
    old = legacy / "kiba"
    report = read_json(work / "report.json")
    require(report["target_ids"] == list(targets) and report["missing_contacts"] == [SPECIAL]
            and report["missing_geometry"] == [SPECIAL], "Wrong staging protocol")
    require(list(read_json(old / "targets.txt").items()) ==
            [(k, v) for k, v in targets.items() if k != SPECIAL], "Legacy IDs differ")
    require(digest(base / "targets_embedding.npy") == report["embeddings_sha256"], "Embeddings changed")
    for name in ("drugs.txt", "targets.txt", "affinities", "train_set.txt", "test_set.txt"):
        require(digest(base / name) == digest(BASE / name), f"Source changed: {name}")
    old_geo = legacy / GEO.relative_to(ROOT / "data")
    require(digest(old_geo) == report["geometry_sha256"], "Legacy geometry changed")
    geo = torch.load(old_geo, map_location="cpu", weights_only=False)
    require(list(geo) == [k for k in targets if k != SPECIAL], "Legacy geometry order differs")
    graphs, geometry = {}, {}
    graph_hash = digest(ROOT / "GraphInput.py")
    for key, seq in targets.items():
        item = torch.load(work / (key + ".pt"), map_location="cpu", weights_only=False)
        inputs = item["inputs"]
        require(item["id"] == key and inputs["sequence"] == seq
                and inputs["graph_code"] == graph_hash, f"Stale graph: {key}")
        require(inputs["aln"] == digest(old / "aln" / (key + ".aln")), f"Changed alignment: {key}")
        if key == SPECIAL:
            require(item["edges"] is None and inputs["contact"] is None, "Unexpected P78527 contacts")
            edges = sequence_edges(len(seq))
            geometry[key] = {"status": "missing_geometry", "length": len(seq)}
        else:
            require(inputs["contact"] == digest(old / "pconsc4" / (key + ".npy")), f"Changed map: {key}")
            edges = item["edges"]
            geometry[key] = geo[key]
        graphs[key] = (len(seq), item["x"], edges)

    destinations = [*INPUTS, BASE / "targets_embedding.provenance.json"]
    for dest in destinations:
        require(not dest.exists(), f"Not overwriting {dest}; use a fresh extracted folder.")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        temp = Path(tmp)
        local = temp / "data/kiba"
        local.mkdir(parents=True)
        for name in ("drugs.txt", "targets.txt"):
            shutil.copyfile(BASE / name, local / name)
        for dest in destinations:
            path = temp / dest.relative_to(ROOT)
            path.parent.mkdir(parents=True, exist_ok=True)
            if dest == GEO:
                torch.save(geometry, path)
            elif dest.name == "target_graph.pt":
                torch.save(graphs, path)
            else:
                shutil.copyfile(base / dest.name, path)
                require(digest(path) == digest(base / dest.name), f"Copy error: {dest.name}")
        check(temp / "data")
        for dest in destinations:
            dest.parent.mkdir(parents=True, exist_ok=True)
            (temp / dest.relative_to(ROOT)).rename(dest)
    print("ASSEMBLED: 118254 labels, 229 targets, 228 structures. P78527 is explicitly masked.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--staged", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--accept-missing-p78527", action="store_true")
    args = parser.parse_args()
    if not args.accept_missing_p78527:
        parser.error("Read README.md first. To use sequence adjacency and no geometry for P78527, pass --accept-missing-p78527.")
    require(args.staged.resolve() != ROOT.resolve(), "Never assemble in the staging folder")
    assemble(args.staged.resolve(), args.legacy.resolve())
