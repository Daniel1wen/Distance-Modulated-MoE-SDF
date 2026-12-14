"""Regression tests for the report's estimands. No third-party imports."""

import csv
import shutil
import tempfile
import unittest
from pathlib import Path
from statistics import mean

from scripts import verify


class ReportTests(unittest.TestCase):
    def test_gear_weight_and_ablation(self):
        shapes, scores = verify.load(verify.RESULTS, True)
        data, scales = verify.summarize(shapes, scores)
        verify.compare(data, scales)
        row = data["sensitivity"][-1]
        other = [x["near"] for x in data["by_class"]
                 if x["category"] != "gear" and x["method"] == "C2"]
        self.assertAlmostEqual(row["C2"], mean(other + [scores["462520", "C2"]["near"]]), places=15)
        self.assertEqual(round(row["vs_A_pct"], 2), 1.31)
        ablation = data["comparisons"][2]
        self.assertEqual(round(ablation["near_pct"], 2), 7.84)
        self.assertEqual(round(ablation["overall_pct"], 2), 7.82)

    def test_duplicate_or_missing_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copy(verify.RESULTS / "history.csv", root)
            rows = verify.read(verify.RESULTS / "errors.csv")
            for bad in (rows[:-1], rows + [rows[0]]):
                with (root / "errors.csv").open("w", newline="") as f:
                    out = csv.DictWriter(f, fieldnames=list(rows[0]))
                    out.writeheader()
                    out.writerows(bad)
                with self.assertRaises(ValueError):
                    verify.load(root, True)


if __name__ == "__main__":
    unittest.main()
