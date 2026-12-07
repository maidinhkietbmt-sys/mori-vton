import importlib.util
import os
import shutil
import unittest
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from scripts import check_garment as cg

REPO = Path(__file__).resolve().parents[1]
SAMPLE_GARMENT = REPO / "data" / "mau" / "garment.webp"  # áo đang mặc trên người mẫu
WEIGHTS = Path(os.environ.get("MORI_WEIGHTS", Path.home() / "mori-weights"))
HAS_CV2 = importlib.util.find_spec("cv2") is not None

GRAY, NAVY, RED = (235, 235, 235), (30, 40, 90), (180, 30, 40)


def canvas(width=600, height=800, color=GRAY):
    return np.full((height, width, 3), color, dtype=np.uint8)


def shirt(image, x1, y1, x2, y2, color=NAVY):
    """Thân áo và hai tay áo, đủ giống hình áo để kiểm tra tách nền."""
    image[y1:y2, x1:x2] = color
    arm = (x2 - x1) // 4
    image[y1:y1 + (y2 - y1) // 3, max(0, x1 - arm):x1] = color
    image[y1:y1 + (y2 - y1) // 3, x2:x2 + arm] = color
    return image


def joined(result):
    return " | ".join(result.errors + result.warnings)


@unittest.skipUnless(HAS_CV2, "cần OpenCV (venv mori-vton)")
class FlatLayTest(unittest.TestCase):
    def test_single_garment_on_plain_background_passes(self):
        result = cg.analyze_flat_lay(shirt(canvas(), 180, 200, 420, 600))
        self.assertTrue(result.ok, joined(result))
        self.assertEqual(result.warnings, [])
        self.assertEqual(result.metrics["items"], 1)
        self.assertGreater(result.metrics["item_fill"], 0.2)

    def test_two_garments_are_rejected(self):
        image = shirt(canvas(800, 600), 80, 150, 300, 450)
        shirt(image, 480, 150, 700, 450, RED)
        result = cg.analyze_flat_lay(image)
        self.assertFalse(result.ok)
        self.assertIn("2 món", joined(result))

    def test_small_label_is_not_a_second_item(self):
        image = shirt(canvas(), 180, 200, 420, 600)
        image[650:665, 280:300] = RED  # nhãn nhỏ dưới vạt áo
        self.assertTrue(cg.analyze_flat_lay(image).ok)

    def test_patterned_garment_stays_one_item(self):
        image = shirt(canvas(), 180, 200, 420, 600)
        image[220:580:20, 180:420] = GRAY  # sọc ngang cùng màu nền
        result = cg.analyze_flat_lay(image)
        self.assertTrue(result.ok, joined(result))
        self.assertEqual(result.metrics["items"], 1)

    def test_cluttered_background_is_rejected(self):
        rng = np.random.default_rng(0)
        image = rng.integers(0, 256, (800, 600, 3), dtype=np.uint8)
        result = cg.analyze_flat_lay(image)
        self.assertFalse(result.ok)
        self.assertIn("Nền ảnh áo không đồng màu", joined(result))

    def test_garment_touching_edges_warns(self):
        image = canvas()
        image[0:800, 0:450] = NAVY  # áo tràn hết mép trái, trên, dưới
        result = cg.analyze_flat_lay(image)
        self.assertIn("chạm mép", joined(result))

    def test_tiny_garment_warns(self):
        result = cg.analyze_flat_lay(shirt(canvas(), 280, 350, 340, 450))
        self.assertTrue(result.ok, joined(result))
        self.assertIn("Cắt ảnh sát hơn", joined(result))

    def test_garment_same_color_as_background_is_rejected(self):
        result = cg.analyze_flat_lay(shirt(canvas(), 180, 200, 420, 600, color=(230, 230, 232)))
        self.assertFalse(result.ok)
        self.assertIn("Không tách được", joined(result))


class PeopleTest(unittest.TestCase):
    def test_person_in_flat_lay_is_rejected(self):
        result = cg.evaluate_people(600, 800, [(100, 50, 500, 780)], "flat-lay")
        self.assertFalse(result.ok)
        self.assertIn("có người", joined(result))

    def test_small_false_detection_in_flat_lay_is_ignored(self):
        self.assertTrue(cg.evaluate_people(600, 800, [(10, 10, 60, 80)], "flat-lay").ok)

    def test_model_photo_needs_a_person(self):
        self.assertFalse(cg.evaluate_people(600, 800, [], "model").ok)
        self.assertTrue(cg.evaluate_people(600, 800, [(100, 50, 500, 780)], "model").ok)

    def test_model_photo_with_two_people_warns(self):
        result = cg.evaluate_people(1000, 800, [(50, 50, 450, 780), (550, 60, 950, 770)], "model")
        self.assertTrue(result.ok)
        self.assertIn("2 người", joined(result))

    def test_unknown_photo_type_raises(self):
        with self.assertRaises(ValueError):
            cg.evaluate_people(600, 800, [], "hanger")


class FakeDetector:
    def __init__(self, boxes):
        self._boxes = boxes

    def boxes(self, rgb):
        return self._boxes


@unittest.skipUnless(HAS_CV2, "cần OpenCV (venv mori-vton)")
class CheckGarmentFileTest(unittest.TestCase):
    def setUp(self):
        self.root = REPO / f"check-{uuid.uuid4().hex[:8]}"
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)

    def save(self, array, name):
        path = self.root / name
        Image.fromarray(array).save(path)
        return path

    def test_flat_lay_file_combines_people_and_background_checks(self):
        path = self.save(shirt(canvas(), 180, 200, 420, 600), "ao.png")
        self.assertTrue(cg.check_garment(path, "flat-lay", FakeDetector([])).ok)
        rejected = cg.check_garment(path, "flat-lay", FakeDetector([(100, 50, 500, 780)]))
        self.assertFalse(rejected.ok)

    def test_without_detector_warns_and_small_image_warns(self):
        path = self.save(shirt(canvas(300, 400), 90, 100, 210, 300), "nho.png")
        result = cg.check_garment(path, "flat-lay")
        self.assertTrue(result.ok, joined(result))
        self.assertIn("Chưa kiểm tra có người", joined(result))
        self.assertIn("Ảnh áo nhỏ", joined(result))

    def test_check_rows_reads_photo_type(self):
        path = self.save(shirt(canvas(), 180, 200, 420, 600), "ao.png")
        rows = [{"id": "a", "garment": path, "garment_photo_type": "flat-lay"},
                {"id": "b", "garment": path, "garment_photo_type": "model"}]
        results = cg.check_rows(rows)
        self.assertTrue(results["a"].ok)
        self.assertNotIn("items", results["b"].metrics, "ảnh model không phân tích nền")


HAS_MODELS = (
    HAS_CV2
    and importlib.util.find_spec("onnxruntime") is not None
    and importlib.util.find_spec("fashn_vton") is not None
    and (WEIGHTS / "dwpose" / "yolox_l.onnx").is_file()
)


@unittest.skipUnless(HAS_MODELS, "cần venv mori-vton và trọng số DWPose (MORI_WEIGHTS)")
class DetectorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = cg.check_person.PersonDetector(str(WEIGHTS))

    def test_sample_model_photo(self):
        self.assertTrue(cg.check_garment(SAMPLE_GARMENT, "model", self.detector).ok)

    def test_sample_declared_flat_lay_is_rejected(self):
        result = cg.check_garment(SAMPLE_GARMENT, "flat-lay", self.detector)
        self.assertFalse(result.ok)
        self.assertIn("có người", joined(result))


if __name__ == "__main__":
    unittest.main()
