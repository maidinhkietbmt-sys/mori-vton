import importlib.util
import io
import json
import shutil
import sys
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts import eval_metrics


class EvalMetricsTest(unittest.TestCase):
    def setUp(self):
        # Dùng quyền kế thừa từ workspace để Python 3.12 chạy được trong sandbox Windows.
        self.root = Path.cwd() / f"eval-{uuid.uuid4().hex[:8]}"
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)
        self.pairs = self.root / "pairs.csv"
        self.out = self.root / "out"
        self.out.mkdir()
        self.real = self.root / "real"
        self.real.mkdir()
        for path in (
            self.root / "target.png", self.out / "a.png", self.out / "b.png",
            self.out / "c.png", self.real / "real.png",
        ):
            Image.fromarray(np.full((9, 5), 81, dtype=np.uint8)).save(path)
        (self.out / "run.json").write_text(json.dumps({
            "results": [{"id": item} for item in "abc"],
        }), encoding="utf-8")
        self.pairs.write_text(
            "id,person,garment,category,garment_photo_type,target\n"
            "a,person.png,garment.png,tops,model,target.png\n"
            "b,person.png,garment.png,tops,flat-lay,\n"
            "c,person.png,garment.png,bottoms,model,\n"
            "d,person.png,garment.png,bottoms,model,\n",
            encoding="utf-8-sig",
        )

    def test_csv_resolves_target_and_classifies_empty_cell(self):
        rows = eval_metrics.read_pairs(self.pairs)
        self.assertEqual(rows["a"]["target"], self.root / "target.png")
        self.assertIsNone(rows["b"]["target"])

    def test_csv_without_target_column(self):
        self.pairs.write_text(
            "id,person,garment,category,garment_photo_type\n"
            "a,person.png,garment.png,tops,model\n", encoding="utf-8",
        )
        self.assertIsNone(eval_metrics.read_pairs(self.pairs)["a"]["target"])

    def test_resize_returns_rgb_uint8_in_height_width_order(self):
        pixels = eval_metrics.load_image(self.root / "target.png")
        self.assertEqual(pixels.shape, (864, 576, 3))
        self.assertEqual(pixels.dtype, np.uint8)
        self.assertTrue(np.all(pixels == 81))

    def test_groups_use_run_ids_and_split_category_and_mode(self):
        groups = eval_metrics.group_results(self.out, eval_metrics.read_pairs(self.pairs))
        self.assertEqual(groups, {
            ("tops", "paired"): [(self.out / "a.png", self.root / "target.png")],
            ("tops", "unpaired"): [(self.out / "b.png", None)],
            ("bottoms", "unpaired"): [(self.out / "c.png", None)],
        })

    def test_kid_subset_respects_both_sample_counts(self):
        self.assertEqual(eval_metrics.kid_subset_size(100, 10, 3), 3)
        self.assertEqual(eval_metrics.kid_subset_size(100, 4, 10), 4)
        self.assertIsNone(eval_metrics.kid_subset_size(100, 1, 3))

    def test_cli_writes_grouped_report(self):
        results = [{
            "category": "tops", "mode": "paired", "generated_count": 1,
            "ssim": 1.0, "lpips": 0.0, "fid": None, "kid_mean": None,
        }]
        with patch("sys.stdout", new_callable=io.StringIO) as stdout, patch.object(
            eval_metrics, "measure_groups", return_value=results,
        ):
            eval_metrics.main([
                "--run-dir", str(self.out), "--pairs", str(self.pairs),
                "--real-dir", str(self.real),
            ])
        report = json.loads((self.out / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(report["resize"]["width"], 576)
        self.assertEqual(report["real_count"], 1)
        self.assertEqual(report["groups"][0]["ssim"], 1.0)
        self.assertIn("Chế độ", stdout.getvalue())

    def test_missing_torch_error_names_requirements_file(self):
        with patch.dict(sys.modules, {"torch": None}):
            with self.assertRaisesRegex(RuntimeError, "requirements-eval.txt"):
                eval_metrics.measure_groups({}, [], 100)

    @unittest.skipUnless(
        all(importlib.util.find_spec(pkg) for pkg in ("torch", "torchmetrics")),
        "cần torch và torchmetrics",
    )
    def test_ssim_identical_images(self):
        import torch

        group = {("tops", "paired"): [(self.out / "a.png", self.root / "target.png")]}
        # Chạy SSIM thật, thay LPIPS bằng giá trị giả để tránh tải trọng số.
        with patch("torchmetrics.image.lpip.LearnedPerceptualImagePatchSimilarity") as lpips:
            lpips.return_value.eval.return_value.return_value = torch.tensor(0.0)
            (result,) = eval_metrics.measure_groups(group, [self.real / "real.png"], 100)
        self.assertAlmostEqual(result["ssim"], 1.0, places=5)
        self.assertIsNone(result["fid"])
        self.assertIsNone(result["kid_mean"])
