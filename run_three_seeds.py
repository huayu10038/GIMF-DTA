"""Two stages per seed, with validation-only selection and a separate held-out test."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from check_dataset import ROOT, INPUTS, RAW, BASE, check, digest, read_json
from result_io import save_result

SEEDS = (2, 42, 2024)
MAX_EPOCHS = 1000
COMMON = dict(batch_size=512, split_mode="standard", validation_fold=0, attn_heads=4,
              num_graph_tokens=8, geometry_tokens=16, pocket_tokens=8,
              soft_pocket_temperature=0.1, max_geometry_ratio=0.12)
FINETUNE = dict(ssl_weight=0.0, metric_rank_weight=0.05, metric_rm2_weight=0.05,
                metric_rank_temperature=0.2, metric_rank_min_gap=0.1,
                metric_hard_fraction=0.25, metric_num_pairs=8192,
                structure_contrast_weight=0.01, structure_contrast_temperature=0.15,
                pocket_entropy_weight=0.001, anchor_parameter_weight=0.01,
                optimizer_weight_decay=0.0001, v3_projector_lr_scale=0.2,
                v3_geometry_lr_scale=1.0, v3_output_lr_scale=0.5)


def paths(folder):
    return [folder / "best" / (key + ".pt") for key in ("architecture", "predictor")]


def arguments(dataset, folder, stage, seed, epochs=MAX_EPOCHS):
    first = stage == "initialization"
    test = stage == "test"
    options = dict(COMMON, dataset=dataset, seed=seed, cuda_id=os.getenv("GIMF_CUDA_ID", "0"),
                   lr=0.0002 if first else 0.0001,
                   protein_geometry_path=f"data/protein_structures/processed/{dataset}_protein_3d_geometry.pt",
                   selection_metric="mse" if first or dataset == "kiba" else "target2",
                   experiment_protocol="selected_test" if test else "validation")
    if not first:
        options.update(FINETUNE)
        if dataset == "davis":
            options.update(target_mse=0.140, target_ci=0.918, target_rm2=0.808)
    flags = ["--gimf_v21" if first else "--gimf_v3"]
    if test:
        flags.append("--eval_only")
        options["resume_architecture"], options["resume_predictor"] = paths(folder)
    else:
        state = folder / "latest.pt"
        options.update(target_epoch=epochs, evaluation_interval=min(5, epochs),
                       early_stopping_patience=20, early_stopping_min_delta=0.00002,
                       checkpoint_interval=min(5, epochs), state_checkpoint_path=state)
        if state.exists():
            options["resume_state"] = state
        elif not first:
            options["v3_anchor_architecture"], options["v3_anchor_predictor"] = paths(
                folder.parent / "initialization")
    return flags + [s for k, v in options.items() for s in ("--" + k, str(v))]


def run(dataset, root, stage, seed, epochs):
    folder = root / f"seed{seed}" / ("finetune" if stage == "test" else stage)
    folder.mkdir(parents=True, exist_ok=True)
    test = stage == "test"
    action = "test" if test else "validation"
    result = folder / (action + ".json")
    if test and not (folder / "validation.json").is_file():
        raise SystemExit(f"Missing selected model in {folder}. Run train first.")
    state = folder / "latest.pt"
    if test or result.exists() or state.exists():
        for path in paths(folder):
            if not path.is_file() or not path.stat().st_size:
                raise SystemExit(f"Missing best checkpoint: {path}")
    if result.exists():
        print("Already completed:", result)
        return
    if not test and state.is_file():
        # An interruption after the final checkpoint can precede validation.json.
        import torch
        saved = torch.load(state, map_location="cpu", weights_only=False)
        progress = saved["progress"]
        if saved["completed_epoch"] == epochs or progress["no_improvement_checks"] >= 20:
            recovered = dict(seed=seed, count=0, epoch=int(progress["best_validation_epoch"]),
                             metrics=list(map(float, progress["best_validation_result"])))
            save_result(result, recovered)
            print("Recovered completed validation:", result)
            return
        del saved
    cmd = [sys.executable, "-u", "train_test.py", *arguments(dataset, folder, stage, seed, epochs)]
    env = dict(os.environ, GIMF_BEST_DIR=str(folder / "best"), GIMF_RESULT_FILE=str(result))
    log = folder / (action + ".log")
    print(f"Seed {seed} {stage}: {log}", flush=True)
    with log.open("ab") as f:
        status = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    if status.returncode or not result.exists():
        raise SystemExit(f"Failed: {log}\n" + log.read_text(errors="replace")[-1600:])
    print(read_json(result))


def summarize(root, dataset):
    rows = []
    for seed in SEEDS:
        folder = root / f"seed{seed}/finetune"
        val, test = [read_json(folder / (kind + ".json")) for kind in ("validation", "test")]
        if not (val["seed"] == test["seed"] == seed and val["count"] == 0
                and test["count"] == 1 and len(test["metrics"]) == 5
                and test["samples"] == (19709 if dataset == "kiba" else 5010)):
            raise ValueError(f"Inconsistent results for seed {seed}")
        rows.append([seed, val["epoch"], *test["metrics"]])
    path = root / "summary.tsv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle, delimiter="\t")
        w.writerow(["seed", "epoch", "MSE", "CI", "rm2", "Pearson", "AUPR"])
        w.writerows(rows)
        for label, fn in (("mean", statistics.mean), ("sample_sd", statistics.stdev)):
            w.writerow([label, "", *(fn(v) for v in list(zip(*rows))[2:])])
    print("Held-out test summary:", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["kiba", "davis"], nargs="?", default="kiba")
    parser.add_argument("action", choices=["check", "smoke", "train", "test", "all", "summary"],
                        nargs="?", default="train")
    args = parser.parse_args()
    dataset, action = args.dataset, args.action
    root = Path(os.getenv("GIMF_RUN_ROOT", ROOT / "runs" / (dataset + "_masked"))).resolve()
    smoke = action == "smoke"
    if smoke:
        root = root / "smoke"
    if action == "summary":
        summarize(root, dataset)
        return
    sources = list(ROOT.glob("*.py"))
    if dataset == "kiba":
        check()
        sources += INPUTS + [BASE / n for n in RAW]
    else:
        sources += list((ROOT / "data/davis").glob("*"))
        sources.append(ROOT / "data/protein_structures/processed/davis_protein_3d_geometry.pt")
    if action == "check":
        return
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "inputs.json"
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in sources if p.is_file()}
    if manifest.exists():
        if read_json(manifest) != hashes:
            raise SystemExit("Inputs or code changed; choose a new GIMF_RUN_ROOT.")
    else:
        if any(root.glob("seed*")):
            raise SystemExit("Unverified existing runs; choose a new GIMF_RUN_ROOT.")
        manifest.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    for seed in (SEEDS[:1] if smoke else SEEDS):
        if action in ("train", "all", "smoke"):
            for stage in ("initialization", "finetune"):
                run(dataset, root, stage, seed, 1 if smoke else MAX_EPOCHS)
    if action in ("all", "test"):
        for seed in SEEDS:
            run(dataset, root, "test", seed, MAX_EPOCHS)
        summarize(root, dataset)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error))
