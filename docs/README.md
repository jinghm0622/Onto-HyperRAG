# Onto-HyperRAG for intent translation

[中文指南](README.zh-CN.md) · [Quick start](../README.md) · [Commands](commands.md)

[Install the dependencies](../README.md) and [configure the model endpoints](commands.md#model-backed-translation-and-comparison). The commands below send text to these services and may incur charges.

## Offline knowledge construction

### Network-domain ontology design (III-A)

The [ontology](../knowledge/ontology.json) defines six classes — Service, Constraint, Resource, Metric, State and Action. The [schema](../knowledge/schema.json) specifies the allowed source and target types for directed relations.

### Hypergraph construction (III-B)

For automatic extraction, the model identifies concepts, factual blocks and explicit directed relations. [Ontology alignment](../onto-hyperrag/ontology.py) maps aliases to canonical concepts. Each primary hyperedge contains at least three distinct hypernodes. Identical member sets are merged with their source references.

Before user queries arrive, build the intent hypergraph and separate hypernode and hyperedge vector indexes. The `--online` flag enables model API calls during construction.

```sh
python -m hyperrag --data knowledge --online --construction llm build
```

## Online intent translation

### Dual-channel hypergraph retrieval (III-C)

Ontology-constrained query normalization yields entity and relation keywords. Each channel retrieves up to 20 initial candidates using a cosine similarity threshold of 0.40. The hypernode channel expands to incident hyperedges. The hyperedge channel recovers member hypernodes. Both retrieve source text. [Fusion](../onto-hyperrag/operate.py) keeps hyperedge-channel results first, appends unique items from the hypernode channel and preserves both channels' contributions without weighting their scores.

Use the intent in Fig. 1 to inspect the evidence retrieved for emergency traffic prioritization and video rerouting during congestion.

```sh
python -m hyperrag --data knowledge --online --construction llm retrieve "Prioritize emergency traffic and reroute video under congestion."
```

### Hypergraph-guided evidence generation (III-D)

The system reranks candidate hyperedges and selects supporting text. The [evidence package](../onto-hyperrag/evidence.py) supplies the LLM with relevant concepts, higher-order relations and source references for translation into structured network requirements.

Hyperedge reranking combines Jaccard concept overlap (0.40), ontology coverage (0.30), normalized hyperedge weight (0.20) and initial-rank score (0.10).

The following command runs retrieval, evidence selection and translation together using the existing indexes.

```sh
python -m hyperrag --data knowledge --online --construction llm translate "Prioritize emergency traffic and reroute video under congestion."
```

## Evaluation

The [100 development intents](../datatest/intents.json) contain only IDs and questions. Scoring requires separate reference annotations. See the [evaluation commands](commands.md#evaluation) and [ablation guide](../experiments/ablation/README.md).
