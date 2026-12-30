"""Package only reviewed source files and explicitly validated inputs."""
import argparse
from pathlib import Path
import zipfile

from check_dataset import ROOT, INPUTS, BASE, RAW, raw, check, digest


def build(output, data_root, source_only):
    metadata = ["README.md", "requirements.txt", "raw_sha256.json", "run_three_seeds.sh"]
    source = ["build_protein_geometry", "prepare_protein_structures", "data_preprocess",
              "Drug3DInput", "GraphInput", "metrics", "model", "train_test", "utils",
              "check_dataset", "run_three_seeds", "test_submission", "package_submission",
              "result_io", "stage_228", "assemble_masked", "test_masked"]
    paths = [ROOT / f"{p}.py" for p in source] + [ROOT / n for n in metadata]
    paths += [BASE / n for n in RAW]
    entries = {p.relative_to(ROOT): p for p in paths}
    if source_only:
        raw()
        print("Source only: does not contain the seven precomputed inputs.")
    else:
        validated = check(data_root)
        entries.update({dest.relative_to(ROOT): src for dest, src in zip(INPUTS, validated)})
        provenance = data_root / "kiba/targets_embedding.provenance.json"
        if provenance.is_file():
            entries[Path("data/kiba/targets_embedding.provenance.json")] = provenance
    for path in entries.values():
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix == ".py":
            compile(path.read_bytes(), str(path), "exec")
    with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for name, path in entries.items():
            z.write(path, "standard_kiba/" + name.as_posix())
    with zipfile.ZipFile(output) as z:
        bad = z.testzip()
        if bad or len(z.namelist()) != len(entries):
            raise ValueError(f"Invalid archive: {bad}")
    print(output, "files:", len(entries), "sha256:", digest(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    suffix = "masked_source" if args.source_only else "masked_with_features"
    try:
        build(args.out or ROOT.parent / f"GIMF_KIBA_229_{suffix}.zip",
              args.data_root.resolve(), args.source_only)
    except (OSError, KeyError, ValueError) as error:
        raise SystemExit(str(error))
