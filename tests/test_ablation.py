"""Synthetic checks for the two retrieval ablation panels."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from experiments.ablation.__main__ import ALL, PANELS
from experiments.ablation.metrics import score
from experiments.ablation.evidence_selection import original_text_order
from hyperrag.__main__ import DEMO, ROOT, read_json


class AblationTests(unittest.TestCase):
    def test_modes_and_reference_free_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            command = [sys.executable, "-B", "-m", "experiments.ablation",
                       "--data", str(DEMO), "--intents", str(DEMO / "intents.json"),
                       "--cache", str(directory / "cache")]
            def run(name, *extra):
                dest = directory / name
                p = subprocess.run(command + ["--output", str(dest), *extra], cwd=ROOT,
                                   capture_output=True, encoding="utf-8")
                self.assertEqual(p.returncode, 0, p.stderr)
                summary = json.loads(p.stdout)
                self.assertNotIn("metrics_percent", summary)
                return {v: read_json(dest / (v + ".json")) for v in summary["variants"]}

            rows = run("default")
            self.assertEqual(set(rows), set(ALL))
            self.assertTrue(all(r["edge_seeds"] == 0 for r in rows["node-only"]))
            self.assertTrue(all(r["node_seeds"] == 0 for r in rows["edge-only"]))
            self.assertTrue(rows["node-only"][0]["edges"])
            for variant in PANELS["B"]:
                for raw, full in zip(rows[variant], rows["full"]):
                    for key in ("id", "node_seeds", "edge_seeds"):
                        self.assertEqual(raw[key], full[key])
            small = run("small", "--panel", "a", "--k10")
            self.assertEqual(set(small), set(PANELS["A"]))
            for group in small.values():
                self.assertTrue(all(r["node_seeds"] + r["edge_seeds"] <= 10 for r in group))
            solo = run("only", "--variant", "no-all")
            self.assertEqual(solo["no-all"], rows["no-all"])

    def test_original_order_retains_channel_quota(self):
        pool = [{"storage_chunk_id": i, "retrieval_channels": [channel]}
                for i, channel in enumerate(("edge", "edge", "edge", "node"))]
        self.assertEqual(original_text_order(pool, pool[::-1], 2), [pool[0], pool[3]])

    def test_source_scoped_references(self):
        refs = {"q": {"gold_context_ids": ["source"], "gold_concepts": ["a"], "complexity": "hard"}}
        expected = {"q": {"expected_edges": [{"members": ["b", "c", "a"], "source_context_id": "source"}]}}
        row = {"id": "q", "nodes": ["a"], "sources": ["source", "other"],
               "edges": [{"members": ["a", "b", "c"], "sources": ["other"]}]}
        self.assertIsNone(score([row], refs)["HC@10"])
        self.assertEqual(score([row], refs, expected)["HC@10"], 0)
        row["edges"][0]["sources"] = ["source"]
        result = score([row], refs, expected)
        self.assertEqual(result["EP"], 50)
        self.assertEqual(result["nDCG@10"], 100)
        self.assertEqual(result["Hard CER"], 100)
