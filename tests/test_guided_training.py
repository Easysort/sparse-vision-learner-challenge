import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


class GuidedTraining(unittest.TestCase):
    def test_all_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            image = np.random.default_rng(1).integers(0, 256, (64, 80, 3), dtype=np.uint8)
            for i in range(1, 5):
                belt = base / "src" / f"belt_0{i}"
                for kind in ("images", "labels"):
                    (belt / kind / "train").mkdir(parents=True)
                self.assertTrue(cv2.imwrite(str(belt / "images/train/a.png"), image))
                (belt / "labels/train/a.txt").write_text("1 .1 .1 .5 .1 .5 .5\n")
            versions = {}
            for method in ("blackhat", "lab_usm"):
                for task in ("bbox", "seg"):
                    script = Path(__file__).resolve().parents[1] / "training" / f"train_{task}_guided_{method}.py"
                    out = base / task / method
                    subprocess.run([sys.executable, str(script), "--prepare-only",
                                    "--data-root", str(base / "src"), "--prepared-root", str(out)],
                                   check=True)
                    files = sorted(out.rglob("*.png"))
                    self.assertEqual(len(files), 4)
                    self.assertEqual(sum(p.parent.name == "val" for p in files), 1)
                    for path in files:
                        result = cv2.imread(str(path))
                        self.assertEqual(result.shape, image.shape)
                        self.assertFalse(np.array_equal(result, image))
                        np.testing.assert_array_equal(versions.setdefault(method, result), result)
                    for label in out.rglob("*.txt"):
                        self.assertEqual(len(label.read_text().split()), 5 if task == "bbox" else 7)
            self.assertFalse(np.array_equal(*versions.values()))
            for path in (base / "src").rglob("*.png"):
                np.testing.assert_array_equal(cv2.imread(str(path)), image)
