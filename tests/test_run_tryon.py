import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts import check_person, run_tryon


class RunTryonTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.pairs = self.root / "pairs.csv"
        self.out = self.root / "out"
        Image.new("RGB", (512, 768)).save(self.root / "person.png")
        Image.new("RGB", (256, 512)).save(self.root / "garment.png")

    def write_pairs(self, *rows):
        self.pairs.write_text("id,person,garment,category,garment_photo_type\n" + "\n".join(rows),
                              encoding="utf-8-sig")

    def invoke(self, *args):
        with redirect_stdout(io.StringIO()) as out:
            run_tryon.main(["--pairs", str(self.pairs), *args])
        return out.getvalue()

    def test_invalid_or_duplicate_id_is_rejected(self):
        for ids in [("look/01",), ("CON",), ("Look", "look")]:
            with self.subTest(ids=ids):
                self.write_pairs(*(f"{item},person.png,garment.png,tops,model" for item in ids))
                with self.assertRaisesRegex(ValueError, "id"):
                    run_tryon.read_pairs(self.pairs)

    def test_manifest_supports_bom_and_defaults_to_model(self):
        self.pairs.write_text("id,person,garment,category\náo-01,person.png,garment.png,tops\n",
                              encoding="utf-8-sig")
        (row,) = run_tryon.read_pairs(self.pairs)
        self.assertEqual(row["id"], "áo-01")
        self.assertEqual(row["garment_photo_type"], "model")

    def test_preflight_warns_about_small_garment_without_loading_model(self):
        self.write_pairs("a,person.png,garment.png,tops,flat-lay")
        with patch.dict(sys.modules, {"fashn_vton": None}):
            output = self.invoke("--validate-only", "--parser-free")
        self.assertIn("512 px", output)
        self.assertFalse(self.out.exists())

    def test_preflight_rejects_bad_image_and_incompatible_parser_free_rows(self):
        (self.root / "broken.png").write_text("not an image", encoding="utf-8")
        cases = [
            ("a,person.png,broken.png,tops,flat-lay", (), "broken.png"),
            ("a,person.png,garment.png,tops,model", ("--parser-free",), "flat-lay"),
            ("a,person.png,garment.png,tops,flat-lay",
             ("--parser-free", "--no-segmentation-free"), "--no-segmentation-free"),
            ("a,person.png,garment.png,tops,flat-lay", ("--limit", "1"), "--limit"),
        ]
        for row, options, expected in cases:
            with self.subTest(row=row, options=options):
                self.write_pairs(row)
                with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exc:
                    self.invoke("--validate-only", *options)
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(expected, err.getvalue())

    def test_parser_free_flag_is_passed_to_pipeline_and_recorded(self):
        class Pipeline:
            def __init__(self, *, weights_dir, device, allow_human_parser):
                if allow_human_parser:
                    raise AssertionError("parser enabled")
                self.device = device
                self.inference_dtype = "float32"

            def __call__(self, **kwargs):
                return SimpleNamespace(images=[kwargs["person_image"]])

        self.write_pairs("a,person.png,garment.png,tops,flat-lay")
        fashn = SimpleNamespace(TryOnPipeline=Pipeline, __version__="1.5.0+mori.1")
        with patch.dict(sys.modules, {"fashn_vton": fashn}):
            self.invoke("--parser-free", "--no-check", "--weights-dir", str(self.root),
                        "--device", "cpu", "--out", str(self.out))
        run = json.loads((self.out / "run.json").read_text(encoding="utf-8"))
        self.assertTrue(run["params"]["parser_free"])
        self.assertEqual(run["params"]["dtype"], "float32")
        self.assertEqual(run["fashn_version"], "1.5.0+mori.1")
        self.assertEqual(run["results"][0]["garment_photo_type"], "flat-lay")
        self.assertTrue(run["results"][0]["garment_check_warnings"])
        self.assertTrue((self.out / "a.png").is_file())

    def test_all_rejected_pairs_are_logged_without_loading_model(self):
        self.write_pairs("a,person.png,garment.png,tops,model")
        rejected = check_person.CheckResult(False, errors=["Không thấy người"])
        with patch.object(check_person, "check_rows", return_value={"a": rejected}), patch.dict(
            sys.modules, {"fashn_vton": None, "check_person": check_person},
        ):
            with self.assertRaises(SystemExit) as exc:
                self.invoke("--weights-dir", str(self.root), "--out", str(self.out))
        self.assertEqual(exc.exception.code, "Không còn cặp nào để chạy.")
        run = json.loads((self.out / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(run["skipped"], [{"id": "a", "errors": ["Không thấy người"]}])
        self.assertEqual(run["results"], [])
        self.assertIsNone(run["model_load_seconds"])

    def test_garment_check_rejects_flat_lay_with_a_person_before_loading_model(self):
        self.write_pairs("a,person.png,garment.png,tops,flat-lay")
        passed = check_person.CheckResult(True)
        detector = SimpleNamespace(boxes=lambda _: [(10.0, 10.0, 250.0, 500.0)])
        with patch.object(check_person, "check_rows", return_value={"a": passed}), patch.object(
            check_person, "PersonDetector", return_value=detector,
        ), patch.dict(sys.modules, {"fashn_vton": None, "check_person": check_person}):
            with self.assertRaises(SystemExit) as exc:
                self.invoke("--weights-dir", str(self.root), "--out", str(self.out))
        self.assertEqual(exc.exception.code, "Không còn cặp nào để chạy.")
        run = json.loads((self.out / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(run["skipped"][0]["id"], "a")
        self.assertTrue(any("có người" in error for error in run["skipped"][0]["errors"]))

    def test_parser_free_rejects_a_detected_bystander_before_loading_pipeline(self):
        self.write_pairs("a,person.png,garment.png,tops,flat-lay")
        primary = check_person.Person((80, 30, 430, 740), np.full((133, 2), 256), np.ones(133))
        bystander = check_person.Person((0, 30, 40, 100), primary.keypoints, primary.scores)
        with patch.object(check_person, "PersonDetector", return_value=lambda _: [primary, bystander]), patch.dict(
            sys.modules, {"fashn_vton": None, "check_person": check_person},
        ):
            with self.assertRaises(SystemExit) as exc:
                self.invoke("--weights-dir", str(self.root), "--out", str(self.out), "--parser-free")
        self.assertEqual(exc.exception.code, "Không còn cặp nào để chạy.")
        run = json.loads((self.out / "run.json").read_text(encoding="utf-8"))
        self.assertTrue(run["person_check_requires_single"])
        self.assertIn("chỉ còn một người", run["skipped"][0]["errors"][0])
