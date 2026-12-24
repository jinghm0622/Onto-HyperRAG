# Model and retrieval settings

Use the [main commands](../docs/commands.md#model-backed-translation-and-comparison) with [config.json](../config.json). The [100 intents](../datatest/intents.json) contain IDs and questions only. You can build the graph, retrieve evidence and generate predictions. Recomputing the reported scores requires reference annotations, which are excluded from this release.

## Default configuration

| Component | Setting |
| --- | --- |
| Knowledge base | [97 annotated contexts](../knowledge/contexts.json), [106 concepts](../knowledge/ontology.json) and [ontology rules](../knowledge/schema.json) |
| Construction | Source annotations by default. Use `--construction llm` for model-based extraction. |
| Generation | GPT-5.5, reasoning effort `none`, strict fields and shared constraint vocabulary |
| Text chunking | Up to 1,200 tokens per chunk with a 100-token overlap within each source |
| Embeddings | `text-embedding-v1`, 1,536 dimensions |
| Retrieval | Policy-aware dual-channel retrieval, up to 20 initial candidates per channel |
| Cosine threshold | 0.40 |
| Hyperedge ranking | Jaccard concept overlap 0.40, ontology coverage 0.30, normalized hyperedge weight 0.20 and initial-rank score 0.10 |

The offline example uses local hashed vectors for functional checks. The model-backed workflow requires API access.

## Interpreting comparisons

Only Onto-HyperRAG applies [frame verification](../onto-hyperrag/requirement_alignment.py), [resource selection](../onto-hyperrag/resource_scope.py) and [property alignment](../onto-hyperrag/retrieved_properties.py). Resource and property rules were developed on the evaluation set. Performance on independent intents remains unverified.

Archive replay uses the [recorded configuration](manifest.json). The [V3.5 code](v35/) is provided for inspection. Its optional adapters use [additional dependencies](requirements.txt). The [main implementation](../onto-hyperrag/) runs with the [root dependencies](../requirements.txt).

This software extends iMoonLab/Hyper-RAG. See the [license](../LICENSE).
