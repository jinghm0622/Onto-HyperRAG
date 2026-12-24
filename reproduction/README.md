# Experiment settings

Use the [main commands](../docs/commands.md#model-backed-translation-and-comparison) with [config.json](../config.json). The [100 intents](../datatest/intents.json) contain IDs and questions only. You can build the graph, retrieve evidence and generate predictions. Recomputing the reported scores requires reference annotations, which are excluded from this release.

## Configuration for the included data

| Component | Setting |
| --- | --- |
| Knowledge base | [97 annotated contexts](../knowledge/contexts.json), [106 concepts](../knowledge/ontology.json) and [ontology rules](../knowledge/schema.json) |
| Construction | Source annotations by default. Use `--construction llm` for model-based extraction. |
| Generation | GPT-5.5, reasoning effort `none`, strict fields and shared constraint vocabulary |
| Embeddings | `text-embedding-v1`, 1,536 dimensions |
| Retrieval | Policy-aware dual-channel retrieval, up to 20 initial candidates per channel |
| Cosine threshold | 0.20 for `knowledge` by default. Other data directories default to 0.40. Use `--threshold 0.40` to apply the manuscript setting explicitly. |
| Hyperedge ranking | Concept overlap 0.40, ontology coverage 0.30, normalized edge weight 0.20 and initial rank 0.10 |

The offline example uses local hashed vectors for functional checks. The model-backed workflow requires API access.

## Interpreting comparisons

Only Onto-HyperRAG applies [frame verification](../onto-hyperrag/requirement_alignment.py), [resource selection](../onto-hyperrag/resource_scope.py) and [property alignment](../onto-hyperrag/retrieved_properties.py). Resource and property rules were developed on the evaluation set. Performance on independent intents remains unverified.

The [V3.5 code](v35/) is provided for inspection. Its optional adapters use [additional dependencies](requirements.txt). The [main implementation](../onto-hyperrag/) runs with the [root dependencies](../requirements.txt).

This software extends iMoonLab/Hyper-RAG. See the [license](../LICENSE).
