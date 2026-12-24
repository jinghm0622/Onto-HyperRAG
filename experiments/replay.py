"""Offline V3.5 replay. Consume raw replies and retrieved evidence only."""

import json

from hyperrag.refinement import refine_translation


def replay(rows, questions, contexts, ontology):
    if not isinstance(rows, list) or len(rows) != len(questions) or not questions:
        raise ValueError("Expected one raw response per input intent.")
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows) or set(by_id) != {q["id"] for q in questions}:
        raise ValueError("Intent IDs must match the input set exactly.")
    output = []
    for item in questions:
        row = by_id[item["id"]]
        if row["method"] != "onto_hyperrag" or row["question"] != item["question"]:
            raise ValueError(f"Wrong method or question for {item['id']}.")
        if "verification" in row or "raw_response" in row:
            raise ValueError("Expected original responses before verification.")
        record = row["retrieval"]
        raw, evidence = record["response"], record["evidence"]
        if not isinstance(raw, str) or not isinstance(evidence, dict):
            raise ValueError(f"Invalid response or evidence for {item['id']}.")
        check = refine_translation(item["question"], raw, evidence, ontology, contexts)
        if check["status"] == "invalid_frame":
            raise ValueError(f"Invalid model frame for {item['id']}.")
        output.append({"id": item["id"], "intent_frame": json.loads(check["response"])["intent_frame"]})
    return output
