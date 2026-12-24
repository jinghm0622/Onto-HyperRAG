"""Run the public examples without network access or private research files."""

import asyncio
import json
import subprocess
import sys
import tempfile
import unittest

from experiments.__main__ import external
from experiments.slots import FIVE_SLOT_TYPES, frame_triples, gold_frame_sets, predict_frame_sets
from hyperrag.__main__ import DEMO, ROOT, input_directory, load_knowledge, read_json
from hyperrag.evidence import translate


def cli(*args):
    process = subprocess.run(
        [sys.executable, "-B", "-m", *args], cwd=ROOT,
        capture_output=True, encoding="utf-8",
    )
    if process.returncode:
        raise AssertionError(process.stderr)
    return json.loads(process.stdout)


class IntentTestSet(unittest.TestCase):
    def test_questions_only(self):
        rows = read_json(ROOT / "datatest" / "intents.json")
        self.assertEqual(len(rows), 100)
        for row in rows:
            self.assertEqual(set(row), {"id", "question"})
            self.assertTrue(all(isinstance(v, str) and v.strip() for v in row.values()))
        self.assertEqual(len({row["id"] for row in rows}), len(rows))


class PublicExamples(unittest.TestCase):
    def test_inputs_and_references_are_separate(self):
        questions = read_json(DEMO / "intents.json")
        references = read_json(DEMO / "reference/questions.json")
        self.assertEqual({r["complexity"] for r in references}, {"easy", "medium", "hard"})
        self.assertEqual(len({r["id"] for r in references}), len(references))
        self.assertCountEqual(questions, [
            {"id": r["id"], "question": r["question"]} for r in references
        ])
        self.assertEqual(input_directory(DEMO), DEMO)
        with self.assertRaises(ValueError):
            input_directory(ROOT / "private")
        with self.assertRaises(ValueError):
            external(DEMO / "output")

    def test_source_schema(self):
        result = cli("experiments", "--data", "tests/fixtures", "construction",
                     "--reference", "tests/fixtures/reference/construction.json")
        self.assertEqual(result["invalid_source_edges"], 0)
        for unit in result["by_source"].values():
            self.assertEqual((unit["fp"], unit["fn"]), (0, 0))

    @classmethod
    def setUpClass(cls):
        cls.evidence = {}
        with tempfile.TemporaryDirectory() as cache:
            for question in read_json(DEMO / "intents.json"):
                cls.evidence[question["id"]] = cli(
                    "hyperrag", "--data", "tests/fixtures", "--cache", cache,
                    "retrieve", question["question"],
                )

    def test_offline_retrieval(self):
        for ref in read_json(DEMO / "reference/questions.json"):
            with self.subTest(intent=ref["id"]):
                evidence = self.evidence[ref["id"]]
                chunks = evidence["source_chunks"]
                edges = evidence["reranked_hyperedges"]
                sources = {c["chunk_id"]: c["source_context_id"] for c in chunks}
                self.assertEqual(len(sources), len(chunks))
                self.assertEqual(len({frozenset(e["members"]) for e in edges}), len(edges))
                self.assertEqual(set(edges[0]["members"]), set(ref["gold_concepts"]))
                self.assertEqual(set(edges[0]["retrieval_channels"]), {"node", "edge"})
                self.assertEqual({sources[i] for i in edges[0]["source_chunk_ids"]},
                                 set(ref["gold_context_ids"]))
                self.assertNotIn("intent_frame", evidence)
                self.assertNotIn("gold_context_ids", evidence)

    def test_translation_contract(self):
        """Replay hand-written frames to check the interface without calling a model."""
        contexts, ontology, schema = load_knowledge(DEMO)
        settings = read_json(ROOT / "config.json")["deployment_defaults"]
        types = set()
        for ref in read_json(DEMO / "reference/questions.json"):
            with self.subTest(intent=ref["id"]):
                async def mock_chat(prompt, **kwargs):
                    self.assertEqual(set(json.loads(prompt)), {"intent", "evidence"})
                    return json.dumps({"intent_frame": ref["intent_frame"]})

                evidence = self.evidence[ref["id"]]
                result = asyncio.run(translate(ref["question"], evidence, contexts, ontology,
                                               schema, mock_chat, settings))
                frame = result["intent_frame"]
                record = {"retrieval": {"response": json.dumps({"intent_frame": frame})}}
                predicted, _, valid = predict_frame_sets(record, ontology)
                self.assertTrue(valid)
                triples = frame_triples(ref["id"], predicted)
                self.assertEqual(triples, frame_triples(ref["id"], gold_frame_sets(ref, ontology)))
                types.update(t for _, t, _ in triples)
        self.assertEqual(types, set(FIVE_SLOT_TYPES))
