"""Source-level construction, retrieval and intent-level paired evaluation."""

import random

import numpy as np

from hyperrag.ontology import extract_ontology_mentions
from hyperrag.ontology_schema import validate_hyperedge
from .passages import query_term_gain
from .slots import FIVE_SLOT_TYPES, frame_triples, gold_frame_sets, predict_frame_sets


def ratio(hits, total):
    return 100 * hits / total if total else None


def counts(gold, predicted):
    return len(predicted & gold), len(predicted - gold), len(gold - predicted)


def prf(values):
    tp, fp, fn = map(int, values)
    return dict(tp=tp, fp=fp, fn=fn, precision_pct=ratio(tp, tp + fp),
                recall_pct=ratio(tp, tp + fn), f1_pct=ratio(2 * tp, 2 * tp + fp + fn))


def keyed(rows, field="id"):
    by_id = {}
    for row in rows:
        key = row[field]
        if not key or key in by_id:
            raise ValueError(f"Missing or duplicate {field}")
        by_id[key] = row
    return by_id


def construction_units(rows, ontology, schema):
    concepts, edges, relations = set(), set(), set()
    invalid = set()
    for source, row in rows.items():
        concepts.update((source, name) for name in row["concepts"])
        for edge in row["hyperedges"]:
            if isinstance(edge, list):
                edge = {"members": edge}
            assertions = list(edge.get("relation_assertions") or [])
            if edge.get("relation"):
                assertions.append(edge)
            for rel in assertions:
                relations.add((source, rel["relation"], rel["source"], rel["target"]))
            key = (source, frozenset(edge["members"]))
            if edge.get("is_auxiliary"):
                continue
            if not validate_hyperedge(edge, ontology, schema)["valid"]:
                invalid.add(key)
            minimum = int(schema.get("hyperedge_rules", {}).get("min_primary_arity", 3))
            if len(key[1]) >= minimum:
                edges.add(key)
    return dict(concepts=concepts, primary_hyperedges=edges, directed_relations=relations), len(invalid)


def construction(rows, references, ontology, schema):
    actual = keyed(rows)
    expected = keyed(references, "source_id")
    if actual.keys() != expected.keys() or not actual:
        raise ValueError("Construction evaluation requires the same nonempty source ID set.")
    pred, invalid = construction_units(actual, ontology, schema)
    gold, _ = construction_units(expected, ontology, schema)
    return {"by_source": {key: prf(counts(gold[key], pred[key])) for key in gold},
            "invalid_source_edges": invalid,
            "unknown_source_concepts": sum(node not in ontology for _, node in pred["concepts"])}


def retrieval(refs, predictions, ontology, filtered):
    n = complete = hits = returned = expected = mentions = concepts = 0
    for key, ref in refs.items():
        gold = set(ref["gold_context_ids"])
        if not gold:
            continue
        chunks = predictions[key]["retrieval"]["evidence"]["source_chunks"]
        texts = [(c.get("text") or c.get("content") or "").strip() for c in chunks]
        indices = query_term_gain(ref["question"], texts) if filtered else range(len(chunks))
        sources = {chunks[i]["source_context_id"] for i in indices}
        if None in sources or "" in sources:
            raise ValueError("Missing source_context_id in retrieved evidence.")
        found = {v for i in indices for v in extract_ontology_mentions(texts[i], ontology)}
        labels = set(ref["gold_concepts"])
        n += 1
        hits += len(sources & gold)
        returned += len(sources)
        expected += len(gold)
        concepts += len(labels)
        mentions += len(found & labels)
        complete += int(gold <= sources)
    return dict(n_intents=n, hits=hits, returned_sources=returned, gold_sources=expected,
                evidence_precision_pct=ratio(hits, returned), evidence_recall_pct=ratio(hits, expected),
                text_concept_recall_pct=ratio(mentions, concepts), complete_evidence_rate_pct=ratio(complete, n))


def micro(arr):
    tp, fp, fn = np.moveaxis(arr, -1, 0)
    denom = 2 * tp + fp + fn
    return np.divide(200 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)


def resample(group, rng, samples):
    """One sequence of intent multiplicities is shared by all methods."""
    n = len(group)
    draw = np.empty((samples, *group.shape[1:]), dtype=np.int64)
    for start in range(0, samples, 256):
        size = min(256, samples - start)
        indices = np.fromiter((rng.randrange(n) for _ in range(size*n)), dtype=np.int64).reshape(size, n)
        weights = np.zeros((size, n), dtype=np.int64)
        np.add.at(weights, (np.arange(size)[:, None], indices), 1)
        draw[start:start+size] = (weights @ group.reshape(n, -1)).reshape(size, *group.shape[1:])
    return draw


def intervals(point, draws, names):
    scores = micro(draws)
    report = {name: {**prf(point[i]), "ci95_pct": np.quantile(scores[:, i], [.025, .975]).tolist()}
              for i, name in enumerate(names)}
    if "onto_hyperrag" in names:
        idx = names.index("onto_hyperrag")
        estimates = micro(point)
        for i, name in enumerate(names):
            if idx != i:
                report[name]["onto_minus_method_pp"] = float(estimates[idx] - estimates[i])
                report[name]["paired_ci95_pp"] = np.quantile(scores[:, idx]-scores[:, i], [.025, .975]).tolist()
    return report


def compare(questions, predictions, ontology, samples=10000, seed=20261207, filtered=True):
    refs = keyed(questions)
    if samples < 1 or not refs or not predictions:
        raise ValueError("Provide reference intents, predictions and a positive number of bootstrap draws.")
    names = list(predictions)
    if any(not isinstance(q.get("intent_frame"), dict) for q in questions):
        raise ValueError("Missing reference intent_frame")
    truth = {k: frame_triples(k, gold_frame_sets(q, ontology)) for k, q in refs.items()}
    rng = random.Random(seed)
    rows, by_slot, evidence = {}, {}, {}
    for name, records in predictions.items():
        results = keyed(records)
        if results.keys() != refs.keys():
            raise ValueError(f"Unpaired intent IDs for {name}")
        totals = {slot: np.zeros(3, dtype=int) for slot in FIVE_SLOT_TYPES}
        rows[name] = {}
        for key, record in results.items():
            if record["method"] != name or record["question"] != refs[key]["question"]:
                raise ValueError(f"Prediction identity mismatch for {name}")
            if not isinstance(record["retrieval"]["response"], str):
                raise ValueError("Each response must be serialized JSON text.")
            frame, _, _ = predict_frame_sets(record, ontology)
            pred = frame_triples(key, frame)
            rows[name][key] = counts(truth[key], pred)
            for slot in totals:
                totals[slot] += counts({v for v in truth[key] if v[1] == slot},
                                       {v for v in pred if v[1] == slot})
        by_slot[name] = {slot: prf(v) for slot, v in totals.items()}
        if name != "direct_llm":
            evidence[name] = retrieval(refs, results, ontology, filtered)
    groups = {}
    total = np.zeros((len(names), 3), dtype=np.int64)
    bootstrap = np.zeros((samples, len(names), 3), dtype=np.int64)
    strata = {q["complexity"].lower() for q in questions}
    for group in sorted(strata, key=lambda g: (g != "hard", g)):
        ids = sorted(k for k in refs if refs[k]["complexity"].lower() == group)
        block = np.asarray([[rows[m][k] for m in names] for k in ids])
        point, draws = block.sum(axis=0), resample(block, rng, samples)
        total += point
        bootstrap += draws
        groups[group] = {"n": len(ids), "scores": intervals(point, draws, names)}
    return {"bootstrap": {"samples": samples, "seed": seed, "unit": "intent", "stratified": True},
            "by_complexity": groups, "overall": intervals(total, bootstrap, names),
            "by_slot": by_slot, "retrieval": evidence, "passage_filter": "term_gain" if filtered else "none"}
