import copy
import hashlib
import json
from pathlib import Path
import unittest
import conformal_lab as lab
import export_workbench as export


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = export.bundle()

    def test_full_artifact(self):
        self.assertEqual(json.loads((export.ROOT/"docs/evidence.json").read_text()),
                         json.loads(export.encoded()))
        for name, digest in self.data["sources"].items():
            self.assertEqual(hashlib.sha256((export.ROOT/name).read_bytes()).hexdigest(), digest)

    def test_models_scores_and_probes(self):
        self.assertEqual(len(self.data["models"]), 3)
        for item in self.data["models"]:
            model = lab.fit(lab.dataset(item["seed"], "train"))
            self.assertEqual(item["weights"], model.weights)
            self.assertEqual(item["scales"], model.scales)
            for variant in lab.VARIANTS:
                expected = [abs(p.y-model.predict(p.x)) /
                            (model.scale(p.x) if variant == "local" else 1)
                            for p in lab.dataset(item["seed"], "calibration")]
                self.assertEqual(item["scores"][variant], expected)
            self.assertEqual(len(item["probes"]), 486)
            for p in item["probes"]:
                c = lab.calibrate(model, lab.dataset(item["seed"], "calibration"),
                                  p["variant"], p["percent"]/100)
                lo, hi = c.interval(p["x"])
                self.assertEqual(p["lower"], lo if lab.finite(lo) else None)
                self.assertEqual(p["upper"], hi if lab.finite(hi) else None)

    def test_test_labels_do_not_change_exports_of_models(self):
        from unittest.mock import patch
        original = lab.dataset
        def poisoned(seed, split, condition="iid"):
            rows = original(seed, split, condition)
            return tuple(lab.replace(p, y=-p.y) for p in rows) if split == "test" else rows
        before = copy.deepcopy(self.data["models"])
        with patch.object(lab, "dataset", side_effect=poisoned):
            after = export.bundle()["models"]
        for a, b in zip(before, after):
            self.assertNotEqual(a.pop("tests"), b.pop("tests"))
            self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
