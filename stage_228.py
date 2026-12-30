"""Inspect trusted legacy KIBA data. Optionally copy compatible drug features only."""
import argparse
import os
import pickle
import shutil
from pathlib import Path

import numpy as np

from check_dataset import BASE, ROOT, digest, finite, graph_check, raw, read_json, require

MISSING = "P78527"
DRUG_FILES = ("drug-drug-sim.txt", "drugs_embedding.npy", "drug_graph.pt")


def compatible(old, drugs, targets):
    previous = read_json(old / "drugs.txt")
    require(list(previous.items()) == list(drugs.items()), "Drug order, IDs or SMILES differ")
    retained = [(k, v) for k, v in targets.items() if k != MISSING]
    require(list(read_json(old / "targets.txt").items()) == retained,
            "Legacy targets do not match the expected 228 sequences in order")
    with (old / "affinities").open("rb") as f:
        labels = pickle.load(f, encoding="latin1")
    with (BASE / "affinities").open("rb") as f:
        original = pickle.load(f, encoding="latin1")
    common = np.delete(original, list(targets).index(MISSING), axis=1)
    require(np.array_equal(labels, common, equal_nan=True), "Legacy affinity labels or order differ")
    print("MATCH: drug IDs/SMILES, retained target IDs/sequences, and shared affinity labels")


def inspect_inputs(old, targets):
    n = len(targets[MISSING])
    for folder, suffix in (("aln", ".aln"), ("pconsc4", ".npy")):
        files = {k: old / folder / (k + suffix) for k in targets}
        missing = [k for k, p in files.items() if not p.is_file() or not p.stat().st_size]
        print(f"{folder}: {len(files)-len(missing)}/{len(files)} present; missing first 10:", missing[:10])
        if MISSING not in missing:
            try:
                p = files[MISSING]
                if folder == "aln":
                    with p.open() as f:
                        sizes = {len(s.strip()) for s in f if s.strip()}
                    print("P78527 alignment row lengths:", sorted(sizes)[:5], "expected:", n)
                else:
                    matrix = np.load(p, mmap_mode="r", allow_pickle=False)
                    print("P78527 contact map shape:", matrix.shape, "expected:", (n, n))
            except (ValueError, OSError) as exc:
                print(f"Cannot inspect {p}: {exc}")
    structures = old.parent / "protein_structures"
    matches = [p.name for p in (structures / "raw").glob("*P78527*") if p.is_file()]
    print("P78527 local structure filenames (not verified):", matches[:10])
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    cache = Path(os.environ.get("HF_HUB_CACHE", cache))
    for name in ["prot_t5_base_mt_uniref50", "prot_t5_xl_half_uniref50-enc"]:
        snapshots = cache / ("models--Rostlab--" + name) / "snapshots"
        print(name, "local snapshot directories:", len(list(snapshots.glob("*"))))
    sim = old / "target-target-sim.txt"
    if sim.is_file():
        a = np.loadtxt(sim, delimiter=",")
        print("Old target similarity (not copied):", a.shape, "min/max:", a.min(), a.max())
    print("Still needed: 229-target graph, embeddings, similarities and geometry.")


def copy_checked(source, destination):
    expected = digest(source)
    if destination.exists():
        require(digest(destination) == expected, f"Not overwriting different file: {destination}")
        print("Already matches:", destination.name)
        return
    with source.open("rb") as src, destination.open("xb") as out:
        try:
            shutil.copyfileobj(src, out)
            out.flush()
            require(digest(destination) == expected, f"Copy failed verification: {destination}")
        except BaseException:
            out.close()
            destination.unlink(missing_ok=True)
            raise
    print("Copied and verified:", destination.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True, help="Trusted legacy data directory")
    parser.add_argument("--copy-drugs", action="store_true", help="Only if anonymous drug matrices follow drugs.txt")
    args = parser.parse_args()
    old = args.data_root.resolve() / "kiba"
    require(not ROOT.resolve().is_relative_to(args.data_root.resolve()),
            "Unpack the 229 package outside the old data directory")
    drugs, targets = raw()
    inspect_inputs(old, targets)
    compatible(old, drugs, targets)
    import torch
    finite(np.loadtxt(old / DRUG_FILES[0], delimiter=","), (len(drugs), len(drugs)), "drug similarity")
    finite(np.load(old / DRUG_FILES[1], allow_pickle=False), (len(drugs), 384), "drug embedding")
    graph = torch.load(old / DRUG_FILES[2], map_location="cpu", weights_only=False)
    graph_check(graph, drugs, 78)
    print("Drug graph order, shapes and finite values passed. Anonymous rows require source confirmation.")
    if args.copy_drugs:
        for name in DRUG_FILES:
            copy_checked(old / name, BASE / name)
    else:
        print("Read-only check complete. No files copied.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(str(exc))
