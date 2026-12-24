"""Synthetic mechanics tests. All fixtures are created in memory."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.baselines import METHODS
from experiments.metrics import compare, construction
from experiments.runner import prepare, infer, measure, save, summarize
from experiments.slots import canonical_condition_value
from hyperrag import utils
from hyperrag.__main__ import ROOT, read_json
from hyperrag.evidence import translation_instructions


class DemoEncoder:
    def encode_ordinary(self, text):
        return text.split()


def fixtures():
    ontology = {n: {"type": t, "aliases": [n]} for n, t in
                (("alpha", "service"), ("beta", "metric"), ("gamma", "resource"))}
    schema = {"constraint_value_policy": {"allowed_operators": ["<"]},
              "hyperedge_rules": {"min_primary_arity": 3}}
    context = {
        "id": "fixture", "text": "Alpha uses gamma for beta.", "concepts": list(ontology),
        "hyperedges": [{"members": list(ontology)}],
        "constraints_structured": [{"attribute": "beta", "op": "<", "value": 3, "unit": "u"},
                                   {"attribute": "kind", "value": "basic"}],
    }
    return [context], ontology, schema


class Pipeline(unittest.TestCase):
    def test_exact_units(self):
        def norm(value):
            return canonical_condition_value("alpha.beta", value)
        self.assertEqual(norm("<3u"), norm("<3.0 u"))
        self.assertNotEqual(norm("<3u"), norm("<=3u"))
        self.assertNotEqual(norm("<3u"), norm("<3v"))

    def test_graph_members(self):
        rows, ontology, schema = fixtures()
        refs = [{**rows[0], "source_id": "fixture", "hyperedges": [{"members": list(reversed(ontology))}]}]
        result = construction(rows, refs, ontology, schema)
        self.assertFalse(result["by_source"]["primary_hyperedges"]["fn"])

    def test_paired_ids(self):
        with self.assertRaises(ValueError):
            compare([{"id": "a", "intent_frame": {}}], {"direct_llm": []}, {}, samples=2)

    def test_five_methods(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(utils, "tiktoken", None):
            asyncio.run(self.exercise(Path(tmp)))

    async def exercise(self, tmp):
        contexts, ontology, schema = fixtures()
        profile = read_json(ROOT / "config.json")
        contract = {"chat_model": "fake", "embedding_dimension": 4, "construction": "annotations"}
        frame = {"services": ["alpha"], "constraints": {}, "constraint_concepts": [],
                 "actions": [], "resources": ["gamma"], "conditions": []}
        question = {"id": "x", "question": "Alpha uses gamma for beta."}
        refs = [{**question, "complexity": "demo", "intent_frame": frame,
                 "gold_context_ids": ["fixture"], "gold_concepts": list(ontology)}]

        async def embed(texts):
            return np.ones((len(texts), 4), dtype=np.float32)

        async def chat(prompt, system_prompt=None, **kwargs):
            if system_prompt:
                return json.dumps({"intent_frame": frame})
            if "low_level_keywords" in prompt:
                return json.dumps({"low_level_keywords": ["alpha"], "high_level_keywords": ["beta"]})
            return (
                '("Entity" | alpha | service | a | s)\n'
                '("Entity" | beta | metric | b | m)\n'
                '("Entity" | gamma | resource | g | r)\n'
                '("Low-order Hyperedge" | alpha | beta | uses | link | 8)\n'
                '("High-order Hyperedge" | alpha | beta | gamma | uses | joint | link | 8)<|COMPLETE|>'
            )

        for filename, value in (("contexts", contexts), ("ontology", ontology), ("schema", schema)):
            save(tmp / (filename + ".json"), value)
        save(tmp / "settings.json", {"profile": profile, "contract": contract})
        indexes, cost = await prepare(tmp, contexts, ontology, schema, profile, contract, chat, embed)
        self.assertEqual(set(measure(tmp, tmp, 1)), set(cost))
        instructions = translation_instructions(contexts, ontology, schema)
        records = {}
        for name in METHODS:
            rag = indexes["onto" if name == "onto_hyperrag" else "plain"]
            row = await infer(name, question, rag, ontology, profile, chat, instructions, DemoEncoder(), contexts=contexts)
            if name != "direct_llm":
                self.assertTrue(row["retrieval"]["evidence"]["source_chunks"], name)
            self.assertIn("mean_input_tokens", summarize([row]))
            records[name] = [row]
        report = compare(refs, records, ontology, samples=8)
        self.assertEqual(set(report["overall"]), set(METHODS))
        self.assertEqual(set(report["retrieval"]), set(METHODS[1:]))
        self.assertIn("paired_ci95_pp", report["overall"]["hyperrag"])
