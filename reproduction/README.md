# V3.5 source and input provenance

Use the [project root](../README.md) for the runnable pipeline. The [manifest](manifest.json) records input and code digests, generation settings and the digest of the shared instructions. It contains no credentials, questions, reference frames, predictions or scores.

## Inputs and stages

- [Test inputs](../datatest/intents.json) are the original 100 ID and question pairs, in run order. The [97 sources](../knowledge/contexts.json), [106 ontology concepts](../knowledge/ontology.json) and [schema](../knowledge/schema.json) are separate inputs. The sources include factual annotations used for graph construction.
- The generation run used GPT-5.5 with reasoning effort set to none, 1,536-dimensional text-embedding-v1 vectors, annotation-based construction, policy-aware retrieval, strict fields and a shared constraint vocabulary. The [historical profile](v35/reproduce/configs/onto_hyperrag_v35_source_repaired.json) lists an older base chat model. The recorded run used a model override. The root configuration incorporates it.
- The [verification step](../onto-hyperrag/requirement_alignment.py) checked the original generated frames. A later exploratory replay applied [resource scope](../onto-hyperrag/resource_scope.py) followed by [qualitative property alignment](../onto-hyperrag/retrieved_properties.py) to the same responses and retrieved evidence. The replay made no additional model calls. These rules were developed on the evaluation set. Generalization to independent intents remains untested.
- [The runtime wrapper](../onto-hyperrag/refinement.py) applies those stages in sequence to Onto-HyperRAG responses. The comparison entry point leaves baseline outputs unchanged. These rules are specific to the network vocabulary and supported request patterns.

## Replay private model outputs locally

From the project root, supply the original unverified `onto_hyperrag.json` file containing the retrieved evidence and raw replies. The input must cover the same IDs and question texts. The output path must be a new file outside the repository.

```sh
python -m experiments --data knowledge replay --raw ../private/onto_hyperrag.json --output ../refined.json
```

The command writes only IDs and refined intent frames. It makes no model calls, uses no reference labels and computes no scores.

## Optional dependencies

From the project root, use `python -m pip install -r reproduction/requirements.txt` to include the archived validation, retry, HTTP service, Bedrock and SiliconCloud dependencies. The versions come from the local development environment. This file does not establish the exact package versions used in the original experiment. The root CLI and offline replay use only the main requirements.

## Source snapshot

The [v35 directory](v35) preserves source files for the [experiment](v35/reproduce/run_v35_e2e.py), [verification](v35/reproduce/validate_v35_outputs.py), [offline replay](v35/evaluate/v35_hard_resource_scope.py), their imported modules and the deployment profile. The historical scripts refer to private paths and require the original reference files and intermediate outputs for evaluation. Those files are deliberately excluded. Use the top-level commands for the public inputs.

Nineteen of the twenty Python sources with historical digests matched byte for byte. For `hyperrag/ontology.py`, the available release source compiled to a code object equal to the cached Python 3.10 module from the experiment period. Its source digest differs from the historical digest. Both are recorded. The remaining support files were included from the local project and have snapshot digests only.

The graph build can be checked offline. The 71 distinct primary edges link 96 nodes. The index also contains two isolated concepts. Online model outputs may vary. Live scoring requires private annotations.

This software extends iMoonLab/Hyper-RAG. See the [license](../LICENSE) and [project attribution](../README.md).
