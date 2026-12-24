# Onto-HyperRAG for intent translation

[中文指南](README.zh-CN.md) · [Quick start](../README.md) · [Commands](commands.md)

## Method

1. **Network-domain ontology design (III-A).** The [ontology](../knowledge/ontology.json) defines six classes — Service, Constraint, Resource, Metric, State and Action. The [schema](../knowledge/schema.json) specifies the allowed source and target types for directed relations.
2. **Hypergraph construction (III-B).** For automatic extraction, the model identifies concepts, factual blocks and explicit directed relations. [Ontology alignment](../onto-hyperrag/ontology.py) maps aliases to canonical concepts. Each primary hyperedge contains at least three distinct hypernodes. Identical member sets are merged with their source references.
3. **Dual-channel hypergraph retrieval (III-C).** The hypernode channel expands to incident hyperedges. The hyperedge channel recovers member hypernodes. Both retrieve source text. [Fusion](../onto-hyperrag/operate.py) keeps hyperedge-channel results first, appends unique items from the hypernode channel and preserves both channels' contributions without weighting their scores.
4. **Hypergraph-guided evidence generation (III-D).** The system reranks candidate hyperedges and selects supporting text. The [evidence package](../onto-hyperrag/evidence.py) supplies the LLM with relevant concepts, higher-order relations and source references for translation into structured network requirements.

## Run the method

The default retrieval threshold is 0.40, with up to 20 initial candidates per channel. See [configuration](../reproduction/README.md) for the encoder and reranking weights.

Run these commands from the project root after installing the dependencies.

## Follow one intent offline

```sh
python -m hyperrag --data tests/fixtures retrieve "Apply the documented delay and throughput limits to the Lumen stream."
```

The query names two metrics without giving their values. Find `demo-limits` in `source_chunks`. The passage supplies both limits. In `reranked_hyperedges`, inspect the edge containing `lumen_service`, `delay` and `throughput`. Its `retrieval_channels` field records how it was found.

The offline path builds an index from annotated sources and uses hashed vectors. It stops at evidence retrieval. The [reference frame](../tests/fixtures/reference/questions.json) for `demo-medium` encodes these two requirements under `constraints`.

```json
{
  "lumen_service.delay": {"op": "<", "value": 17, "unit": "ms"},
  "lumen_service.throughput": {"op": ">=", "value": 8, "unit": "Mbps"}
}
```

## Generate a frame with a model

Configure `EMB_API_KEY`, `EMB_BASE_URL`, `LLM_API_KEY` and `LLM_BASE_URL` in the environment. Check the model names and embedding dimension in [config.json](../config.json) against your endpoints. Override them via `EMB_MODEL`, `LLM_MODEL` and `EMB_DIM`. Online commands send text to your providers and may incur charges.

```sh
python -m hyperrag --data tests/fixtures --online translate "Apply the documented delay and throughput limits to the Lumen stream."
```

Inspect `intent_frame`, `verification` and `evidence`. If no passage is selected, the command returns `insufficient_evidence`. To extract facts from text using a model, add `--construction llm` before `translate`.

## Retrieval ablations

See the [two panels and command-line options](../experiments/ablation/README.md). Run `python -m experiments.ablation --help` at the project root.

## Evaluation

The [100 development intents](../datatest/intents.json) contain IDs and questions only. The [evaluation commands](commands.md#evaluation) require separate references for scoring. See [synthetic examples](../tests/fixtures/README.md) for sample inputs.

## Offline tests

```sh
python -m unittest discover -s tests -v
```
