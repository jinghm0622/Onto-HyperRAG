# Command reference

Run these commands from the [project root](../README.md).

## Using your own inputs

Replace `../inputs`, `../references.json` and `../run` below with paths outside this checkout. Use UTF-8 JSON. These paths are examples only.

| Input | Required fields |
| --- | --- |
| `contexts.json` | Array of sources with unique `id`, `text`, canonical `concepts` and `hyperedges`. Each edge has `members` and optional `relation_assertions` with `source`, `relation` and `target`. |
| `ontology.json` | Map from canonical ID to `type`, optional `aliases`, `synonyms` and `description`. Types are service, constraint, resource, metric, state and action. |
| `schema.json` | `hyperedge_rules`, `relation_signatures` and `constraint_value_policy.allowed_operators`. Relation signatures use `source_types` and `target_types`. |
| `intents.json` | Array of unique `id` and `question` pairs for the five-method run. |
| `reference/questions.json` | Array of `id`, `question`, `complexity`, `intent_frame`, `gold_context_ids` and `gold_concepts`. Only scoring reads this file. |
| Separate construction references | An array, or an object with a `records` array. Each record includes `source_id`, `concepts` and `hyperedges`. |

For translation, source metadata can supply `constraints_structured` entries with `attribute`, `value`, and an optional `op` and `unit`. The prompt vocabulary is derived from the source metadata. No reference answers enter the generation prompt. See [tests](../tests/test_pipeline.py) for a synthetic interface example.

## Build and retrieve

```sh
python -m hyperrag --data ../inputs build
python -m hyperrag --data ../inputs retrieve "Your network intent"
```

The local demonstration uses source annotations, whitespace tokenization and hashed vectors. It checks the retrieval pipeline without contacting providers. Indexes are cached under the current user's home directory by default. Use `--cache` to choose another external location.

[Configuration](../config.json) controls chunking, top-k, the similarity cutoff and evidence budgets. Both channels use a default cosine similarity threshold of **0.40**. Use `--threshold` to override it. The four hyperedge weights apply to concept overlap, ontology type coverage, normalized edge weight and initial rank.

## Model-backed translation and comparison

Set `EMB_API_KEY`, `EMB_BASE_URL`, `LLM_API_KEY` and `LLM_BASE_URL` in the environment for compatible endpoints. Model overrides are `EMB_MODEL`, `EMB_DIM`, `LLM_MODEL` and `REASONING_EFFORT`. Online commands send input text to those endpoints and may incur charges.

```sh
python -m hyperrag --data ../inputs --online --construction llm translate "Your network intent"
python -m experiments --data ../inputs run --online --construction llm --output ../run
```

For the 100 public questions and the matching knowledge corpus, run the following command after configuring model access.

```sh
python -m experiments --data knowledge run --online --construction llm --intents datatest/intents.json --output ../intent-run
```

This command sends queries to the configured models and saves predictions and runtime measurements. Slot scoring is a separate command requiring reference annotations.

Use a new external output directory for each run. All five methods use the same intents and a common GPT-5.5 backbone by default. The four retrieval-based methods share the same knowledge corpus.

- **Direct LLM** receives the intent with an empty evidence object.
- **Naive RAG** retrieves text chunks by vector similarity.
- **GraphRAG** retrieves pairwise edges and supporting passages.
- **HyperRAG** uses model-extracted keywords and hypergraph retrieval.
- **Onto-HyperRAG** retrieves ontology-aligned concepts and facts, selects source-linked evidence, verifies the generated frame and aligns requested resources and properties with the retrieved sources.

The three retrieval baselines share a plain index built from source text. The commands above use `--construction llm` to extract facts from text for Onto-HyperRAG. Omitting this option selects annotation-based construction. Implementations of the graph baselines follow this project's comparison protocol.

## Retrieval ablations

Run the [ablation experiments](../experiments/ablation/README.md) from the project root. These commands use local hashed vectors and require no credentials. The optional `--k10` control limits the initial candidate budget to ten across channels. The second controls evidence selection on the usual dual-channel retrieval.

```sh
python -m experiments.ablation --panel A
python -m experiments.ablation --panel B
python -m experiments.ablation --variant no-text-rerank --limit 3
```

Use `--help` to list options. The default commands produce retrieval diagnostics only.

## Evaluation

**Construction quality** compares source-scoped concepts, unordered primary-edge member sets and directed relations. It also checks edge validity against the schema. Use `--predicted` to supply independently extracted source records with `id`, `concepts` and `hyperedges`. Otherwise the command evaluates the supplied context annotations.

```sh
python -m experiments --data ../inputs construction --reference ../references.json
python -m experiments --data ../inputs score --predictions ../run
```

Both commands emit JSON to standard output. The scoring directory must contain one file per method named `direct_llm.json`, `naive_rag.json`, `graphrag.json`, `hyperrag.json` and `onto_hyperrag.json`. Each record has `id`, `question`, `method`, and a `retrieval` object containing the JSON string `response` and the `evidence` object. Retrieved passages carry `source_context_id` and `text` or `content`.

- **Slot F1** pools distinct intent, slot type and normalized value triples. The five scored slot types are service, constraint concept, constraint value, action and resource. Network states provide context and are excluded from scoring. Numeric formatting is normalized while preserving comparison operators and units.
- **Retrieval** reports evidence precision, evidence recall, text concept recall and complete evidence rate for intents with reference sources. The common term-gain filter runs only for retrieval scoring. Use `--filter none` to inspect unfiltered retrieval.
- **Uncertainty** uses 10,000 paired, intent-level bootstrap draws stratified by complexity. The report includes 95% percentile intervals for micro F1 and the difference between Onto-HyperRAG and each baseline. Set `--samples` and `--seed` to change the draws.
- **Operational cost** is recorded in the external run directory. It includes build time, index bytes, fresh-process RSS deltas, retrieval and generation latency, and end-to-end timing through verification. Token counts use o200k_base for the final system and user text and visible output. Evidence tokens are the incremental prompt length over an empty evidence object. Provider billing, hidden reasoning and earlier extraction calls are excluded. Change `--memory-repeats` to control repeated index loads.
