# From intent to evidence and requirements

[中文指南](README.zh-CN.md) · [Project setup](../README.md) · [Example files](../tests/fixtures/README.md)

The [100 test questions](../datatest/intents.json) contain only IDs and intent text. See the [experiment settings](../reproduction/README.md) for the matching knowledge files. This walkthrough uses separate synthetic fixtures.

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

## Code map

| Stage | Entry point |
| --- | --- |
| Ontology and construction | [Concept alignment](../onto-hyperrag/ontology.py), [schema](../onto-hyperrag/ontology_schema.py), [index_documents](../onto-hyperrag/index.py) and [extraction prompts](../onto-hyperrag/prompt.py) |
| Dual-channel retrieval | [operate.py](../onto-hyperrag/operate.py) expands nodes to incident edges and edges to member nodes. `merge_channel_contexts` combines results with edge-channel items first and preserves channel labels. |
| Evidence selection | [prepare_translation_evidence](../onto-hyperrag/evidence.py) selects supporting text and hyperedges. The four weights in [config.json](../config.json) rerank hyperedges after fusion. |
| Translation | [translate](../onto-hyperrag/evidence.py) sends the intent and selected evidence with [task instructions](../onto-hyperrag/vocabulary.py) and [checks the frame](../onto-hyperrag/requirement_alignment.py). |
| Evaluation | [Five methods](../experiments/baselines.py), [slot matching](../experiments/slots.py), [metrics and bootstrap](../experiments/metrics.py), [execution and profiling](../experiments/runner.py) |

The scorer reads the assigned complexity label from each reference. It scores service, constraint concept, constraint value, action and resource. Conditions supply context. Comparisons preserve operators and units, so `< 17 ms` and `<= 17 ms` differ. See the [command reference](commands.md) for comparison and scoring commands.


## Offline tests

```sh
python -m unittest discover -s tests -v
```
