"""Check the public inputs and recorded configuration without loading answers."""

import hashlib
import unittest

from experiments.replay import replay
from hyperrag.__main__ import KNOWLEDGE, ROOT, load_knowledge, load_profile, read_json
from hyperrag.evidence import translation_instructions
from hyperrag.refinement import refine_translation


class V35Inputs(unittest.TestCase):
    def test_snapshot(self):
        manifest = read_json(ROOT / "reproduction/manifest.json")
        for folder, entries in ((ROOT, manifest["data_sha256"]),
                                (ROOT / "reproduction/v35", manifest["source_sha256"])):
            for name, expected in entries.items():
                with self.subTest(file=name):
                    self.assertEqual(hashlib.sha256((folder / name).read_bytes()).hexdigest(), expected)
        contexts, ontology, schema = load_knowledge(KNOWLEDGE)
        self.assertEqual((len(contexts), len(ontology)), (97, 106))
        for directory in (KNOWLEDGE, ROOT / "tests/fixtures"):
            self.assertEqual(load_profile(directory)["deployment_defaults"]["cosine_threshold"], 0.40)
        self.assertEqual(manifest["generation"]["cosine_threshold"], 0.20)
        instructions = translation_instructions(contexts, ontology, schema)
        self.assertEqual(hashlib.sha256(instructions.encode()).hexdigest(),
                         manifest["instructions_sha256"])

    def test_replay_rejects_mismatched_questions(self):
        item = {"id": "a", "question": "Requested service"}
        wrong = dict(item, method="onto_hyperrag", question="A different request")
        with self.assertRaisesRegex(ValueError, "Wrong method or question"):
            replay([wrong], [item], [], {})

    def test_invalid_frame_stops_before_refinement(self):
        check = refine_translation("Report the gateway.", "bad JSON", {}, {}, [])
        self.assertEqual(check["status"], "invalid_frame")
        self.assertNotIn("alignment", check)
