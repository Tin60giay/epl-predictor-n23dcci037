import csv
import json
import re
import unittest

from epl.paths import ROOT, WEB, RESULTS


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script = (WEB / "demo_data.js").read_text(encoding="utf-8")
        cls.seasons = json.loads(script.split(" = ", 1)[1].strip().removesuffix(";"))["seasons"]

    def test_local_links(self):
        for file, pattern in [
            ("index.html", r'(?:href|src)="([^"]+)"'),
            ("README.md", r'\]\(([^)]+)\)'),
        ]:
            for url in re.findall(pattern, (ROOT / file).read_text(encoding="utf-8")):
                if not url.startswith(("https://", "#")):
                    self.assertTrue((ROOT / url.split("#")[0]).exists(), url)

    def test_played_matches(self):
        for season, count in [("2024-25", 380), ("2026-27", 150)]:
            data = self.seasons[season]
            self.assertEqual(len(data["matches"]), count)
            for model, stats in data["summary"].items():
                hits = sum(m["pred"][model] == m["actual"] for m in data["matches"])
                self.assertEqual(stats["correct"], hits)
                self.assertAlmostEqual(stats["accuracy"], hits * 100 / count, delta=0.005)

    def test_dashboard_matches_saved_results(self):
        for version, key, model in [
            ("v1", "v1", "RandomForest"), ("v2", "v2", "RandomForest"),
            ("v3a", "v3a", "LogisticRegression"), ("v3b", "v3b", "RandomForest"),
            ("v3b", "v3b_lr", "LogisticRegression"),
        ]:
            with (RESULTS / version / "test_metrics.csv").open(encoding="utf-8") as f:
                row = next(r for r in csv.DictReader(f) if r["model"] == model)
            accuracy = float(row.get("test_accuracy", row.get("accuracy")))
            self.assertEqual(round(accuracy * 100, 2), self.seasons["2024-25"]["summary"][key]["accuracy"])

    def test_unplayed_fixtures(self):
        upcoming = self.seasons["2026-27-next"]
        self.assertTrue(upcoming["isUpcoming"])
        self.assertEqual(len(upcoming["matches"]), 10)
        for match in upcoming["matches"]:
            self.assertIsNone(match["actual"])
            self.assertIn(match["pred"]["v2"], ("H", "D", "A"))
            for model in ("market", "v3b", "v3b_lr"):
                self.assertIsNone(match["pred"][model])
        for stats in upcoming["summary"].values():
            self.assertIsNone(stats["accuracy"])
