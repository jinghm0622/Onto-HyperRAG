"""Check public inputs, source integrity and the default retrieval configuration."""

import hashlib
import unittest

from experiments.replay import replay
from hyperrag.__main__ import KNOWLEDGE, ROOT, load_knowledge, load_profile, read_json
from hyperrag.evidence import translation_instructions
from hyperrag.refinement import refine_translation


class V35Inputs(unittest.TestCase):
    def test_release_integrity(self):
        snapshot = ROOT / "reproduction/v35"
        files = [ROOT / "datatest/intents.json", *KNOWLEDGE.glob("*.json"),
                 *snapshot.rglob("*.py"), *snapshot.rglob("*.json")]
        checksum = hashlib.sha256()
        for path in sorted(files, key=lambda p: p.relative_to(ROOT).as_posix()):
            checksum.update(hashlib.sha256(path.read_bytes()).digest())
        self.assertEqual(checksum.hexdigest(),
                         "5309267e1cef8b3e8606bd1008727789ce2ce7f625d3c9511ecf3919e4c4e05a")

    def test_public_configuration(self):
        contexts, ontology, schema = load_knowledge(KNOWLEDGE)
        self.assertEqual((len(contexts), len(ontology)), (97, 106))
        for directory in (KNOWLEDGE, ROOT / "tests/fixtures"):
            self.assertEqual(load_profile(directory)["deployment_defaults"]["cosine_threshold"], 0.40)
        instructions = translation_instructions(contexts, ontology, schema)
        self.assertEqual(hashlib.sha256(instructions.encode()).hexdigest(),
                         "64607e6a43633ef846522ed27ba83ea6e732fdc7c5f6f40349698e384f64c1d8")

    def test_replay_rejects_mismatched_questions(self):
        item = {"id": "a", "question": "Requested service"}
        wrong = dict(item, method="onto_hyperrag", question="A different request")
        with self.assertRaisesRegex(ValueError, "Wrong method or question"):
            replay([wrong], [item], [], {})

    def test_invalid_frame_stops_before_refinement(self):
        check = refine_translation("Report the gateway.", "bad JSON", {}, {}, [])
        self.assertEqual(check["status"], "invalid_frame")
        self.assertNotIn("alignment", check)
