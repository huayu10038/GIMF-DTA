"""Offline regression tests. No real training or held-out evaluation."""
import csv
import json
import tempfile
import unittest
import pickle
import numpy as np
import stage_228
from pathlib import Path
from unittest.mock import patch

import torch
import run_three_seeds as runner
from check_dataset import graph_check, raw


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "seed2/finetune"
        self.folder.mkdir(parents=True)

    def test_raw(self):
        raw()

    def test_paper_configuration(self):
        from utils import argparser
        for dataset in ("davis", "kiba"):
            for stage in ("direct", "initialization", "finetune", "test"):
                flags = [] if stage == "direct" else runner.arguments(dataset, self.folder, stage, 2)
                with self.subTest(dataset=dataset, stage=stage), patch("sys.argv", ["train_test.py", *flags]):
                    opts = argparser()
                    self.assertEqual((opts.geometry_tokens, opts.soft_pocket_temperature,
                                      opts.max_geometry_ratio, opts.structure_contrast_weight),
                                     (16, 0.1, 0.12, 0.01))
                    if flags:
                        self.assertEqual(opts.dataset, dataset)
                        self.assertEqual(opts.lr, 0.0002 if stage == "initialization" else 0.0001)

    def test_legacy_mapping(self):
        drugs, targets = raw()
        old = self.root / "legacy"
        old.mkdir()
        (old / "drugs.txt").write_text(json.dumps(drugs))
        targets_old = {k: v for k, v in targets.items() if k != "P78527"}
        (old / "targets.txt").write_text(json.dumps(targets_old))
        with (stage_228.BASE / "affinities").open("rb") as f:
            labels = pickle.load(f, encoding="latin1")
        reduced = np.delete(labels, 128, axis=1)
        (old / "affinities").write_bytes(pickle.dumps(reduced))
        stage_228.compatible(old, drugs, targets)
        reduced[np.isfinite(reduced)] += 1
        (old / "affinities").write_bytes(pickle.dumps(reduced))
        with self.assertRaisesRegex(ValueError, "labels"):
            stage_228.compatible(old, drugs, targets)
        (old / "drugs.txt").write_text(json.dumps(dict(reversed(list(drugs.items())))))
        with self.assertRaisesRegex(ValueError, "Drug order"):
            stage_228.compatible(old, drugs, targets)

    def test_copy_never_replaces_existing_file(self):
        src, dst = self.root / "input", self.root / "copy"
        src.write_bytes(b"original")
        stage_228.copy_checked(src, dst)
        stage_228.copy_checked(src, dst)
        src.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "overwriting"):
            stage_228.copy_checked(src, dst)
        self.assertEqual(dst.read_bytes(), b"original")

    def test_bad_graph_order(self):
        with self.assertRaisesRegex(ValueError, "order"):
            graph_check({"b": None, "a": None}, {"a": "", "b": ""}, 78)

    def test_stage_flags(self):
        def args(stage):
            return runner.arguments("kiba", self.folder, stage, 2)
        self.assertIn("--gimf_v21", args("initialization"))
        initial = args("finetune")
        self.assertEqual(initial[initial.index("--selection_metric")+1], "mse")
        self.assertIn("--v3_anchor_predictor", initial)
        (self.folder / "latest.pt").touch()
        resume = args("finetune")
        self.assertIn("--resume_state", resume)
        self.assertNotIn("--v3_anchor_predictor", resume)
        self.assertNotIn("--v3_anchor_architecture", resume)
        test = args("test")
        self.assertIn("--eval_only", test)
        self.assertIn("--resume_predictor", test)
        self.assertNotIn("--resume_state", test)

    @patch("run_three_seeds.subprocess.run")
    def test_recover_and_no_repeat(self, command):
        for seed in runner.SEEDS:
            folder = self.root / f"seed{seed}/finetune"
            for path in runner.paths(folder):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"not a model")
            progress = {"best_validation_result": [1.0]*5, "best_validation_epoch": 250,
                        "no_improvement_checks": 10}
            torch.save(dict(completed_epoch=300, progress=progress), folder / "latest.pt")
            runner.run("kiba", self.root, "finetune", seed, 300)
            result = dict(seed=seed, count=1, samples=19709, metrics=[runner.SEEDS.index(seed)]*5)
            (folder / "test.json").write_text(json.dumps(result))
            runner.run("kiba", self.root, "test", seed, 300)
        command.assert_not_called()
        runner.summarize(self.root, "kiba")
        with (self.root / "summary.tsv").open() as f:
            rows = list(csv.reader(f, delimiter="\t"))
        self.assertEqual([float(r[2]) for r in rows[-2:]], [1.0, 1.0])

    def test_test_requires_validation(self):
        with self.assertRaises(SystemExit):
            runner.run("kiba", self.root, "test", 2, 300)


if __name__ == "__main__":
    unittest.main()
