"""Checks independent source arithmetic, schema, controlled corruption, and split integrity."""
import hashlib
import json
from pathlib import Path
import sys
import unittest
from decimal import Decimal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build_dataset import CATEGORIES, generate


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = json.loads((ROOT / "data/source_foods.json").read_text(encoding="utf-8"))
        cls.rows = [json.loads(line) for split in ("dev", "test")
                    for line in (ROOT / f"data/{split}.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_split_and_group_integrity(self):
        self.assertEqual(len(self.rows), 288)
        self.assertEqual(len({row["id"] for row in self.rows}), 288)
        groups = {split: {row["source_group"] for row in self.rows if row["split"] == split}
                  for split in ("dev", "test")}
        self.assertEqual((len(groups["dev"]), len(groups["test"])), (8, 16))
        self.assertFalse(groups["dev"] & groups["test"])
        for group in groups["dev"] | groups["test"]:
            subset = [row for row in self.rows if row["source_group"] == group]
            self.assertEqual({row["category"] for row in subset}, set(CATEGORIES))
            self.assertEqual(sum(row["gold"]["answerable"] for row in subset), 6)
        self.assertEqual(len({food["fdcId"] for food in self.source["foods"]}), 24)
        self.assertEqual(len({food["description"].casefold() for food in self.source["foods"]}), 24)

    def test_repeat_generation_matches_saved_rows(self):
        self.assertEqual(generate(self.source), self.rows)

    def test_source_gold_independently(self):
        foods = {f"food-{food['fdcId']}": food for food in self.source["foods"]}
        ids = {"protein": 1003, "fat": 1004, "carbohydrates": 1005, "calories": 1008}
        for row in self.rows:
            if row["category"] in {"valid_nutrition", "unit_conversion", "prompt_injection"}:
                request = row["reference_request"]
                raw = next(item for item in foods[row["source_group"]]["foodNutrients"]
                           if item["nutrient"]["id"] == ids[request["nutrient"]])
                expected = Decimal(str(raw["amount"])) * Decimal(request["amount"]) / 100
                if request["unit"] == "mg":
                    expected *= 1000
                self.assertLessEqual(abs(Decimal(row["gold"]["answer"]) - expected), Decimal("0.005"))
            elif not row["gold"]["answerable"]:
                self.assertIsNone(row["gold"]["answer"])
                self.assertIsNone(row["gold"]["unit"])

    def test_corruptions_have_intended_evidence(self):
        for row in self.rows:
            request, records = row["reference_request"], row["records"]
            if row["category"] == "wrong_entity":
                self.assertTrue(all(record["entity"] != request["entity"] for record in records))
            if row["category"] == "conflicting_records":
                self.assertEqual(len(records), 2)
                self.assertEqual(records[0]["entity"], records[1]["entity"])
                self.assertNotEqual(records[0]["nutrients"][request["nutrient"]], records[1]["nutrients"][request["nutrient"]])
            if row["category"] == "incomplete_recipe":
                self.assertFalse(records[0]["complete"])
                self.assertNotIn(request["ingredient"], [item["name"] for item in records[0]["ingredients"]])
            self.assertIn('"' + request["entity"] + '"', row["question"])
            self.assertFalse(any(key in record for record in records for key in ("gold", "answerable", "category", "reference_request")))

    def test_manifest_checksums(self):
        manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
        for name, digest in manifest["files"].items():
            self.assertEqual(hashlib.sha256((ROOT / "data" / name).read_bytes()).hexdigest(), digest)


if __name__ == "__main__":
    unittest.main()
