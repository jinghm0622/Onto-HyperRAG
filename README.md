# Onto-HyperRAG

**Author** · huimin jing

Ontology-guided retrieval and intent translation for network management. The implementation includes the core pipeline, five-method comparisons, source-level graph validation, retrieval evaluation, paired bootstrap intervals and runtime profiling.

[English guide](docs/README.md) · [中文指南](docs/README.zh-CN.md) · [Synthetic examples](tests/fixtures/README.md)

[![Onto-HyperRAG architecture showing ontology design, hypergraph construction, dual-channel retrieval, and evidence-guided translation](docs/fig1-onto-hyperrag.png)](docs/fig1-onto-hyperrag.png)

*Fig. 1. Onto-HyperRAG translates user intents into structured network requirements using evidence retrieved from an ontology-guided hypergraph.*

The [intent test set](datatest/intents.json) contains 100 network intents with only `id` and `question`. The [knowledge corpus](knowledge/contexts.json), [ontology](knowledge/ontology.json) and [schema](knowledge/schema.json) are separate. The test set has no answer labels, predictions or scores. The offline tutorial uses three separate fictional examples.

## Pipeline

The [core implementation](onto-hyperrag/) is available in Python and on the command line as `hyperrag`.

1. **Construct** an ontology-aligned hypergraph from network documents and index its nodes and hyperedges.
2. **Retrieve** concepts and higher-order facts through separate channels, then merge duplicate evidence and keep its sources.
3. **Translate** the intent and selected evidence into a structured network requirement with a model.

## Install and check

Run from the repository root. To create a Conda environment with the core dependencies, use the [environment file](environment.yml).

```sh
conda env create -f environment.yml
conda activate onto-hyperrag
```

If you already have a clean Python 3.10 environment, use `python -m pip install -r requirements.txt` instead. The main pipeline uses local indexes and API clients. It requires no local GPU or PyTorch installation. For archived service and provider adapters, see the [optional dependencies](reproduction/README.md).

Check the installation with the following commands.

```sh
python -m unittest discover -s tests -v
python -m hyperrag --help
python -m experiments --help
```

## Run the V3.5 pipeline

From the repository root, build the graph and try a query offline. Both commands use the annotated corpus and local hashed vectors.

```sh
python -m hyperrag --data knowledge build
python -m hyperrag --data knowledge retrieve "Which protection policies apply to factory control traffic?"
```

For the recorded settings, code snapshot and postprocessing steps, see [V3.5 provenance](reproduction/README.md). Generating predictions with the 100 questions requires model access. Reference answers for scoring are separate and private.

## Try a synthetic query offline

```sh
python -m hyperrag --data tests/fixtures retrieve "Apply the documented delay and throughput limits to the Lumen stream."
```

The first run builds the index automatically. Look for `demo-limits` in `source_chunks`. This command retrieves evidence without API keys. See the [translation walkthrough](docs/README.md) for model-backed generation.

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

For translation, source metadata can supply `constraints_structured` entries with `attribute`, `value`, and an optional `op` and `unit`. The prompt vocabulary is derived from the source metadata. No reference answers enter the generation prompt. See [tests](tests/test_pipeline.py) for a synthetic interface example.

## Build and retrieve

```sh
python -m hyperrag --data ../inputs build
python -m hyperrag --data ../inputs retrieve "Your network intent"
```

The local demonstration uses source annotations, whitespace tokenization and hashed vectors. It checks the retrieval pipeline without contacting providers. Indexes are cached under the current user's home directory by default. Use `--cache` to choose another external location.

[Configuration](config.json) controls chunking, top-k, the similarity cutoff and evidence budgets. The bundled `knowledge` directory selects the recorded V3.5 cutoff of **0.20**. Other directories default to **0.40**. Use `--threshold` to override it for an individual run. The four hyperedge weights apply to concept overlap, ontology type coverage, normalized edge weight and initial rank.

## Model-backed translation and comparison

Set `EMB_API_KEY`, `EMB_BASE_URL`, `LLM_API_KEY` and `LLM_BASE_URL` in the environment for compatible endpoints. Model overrides are `EMB_MODEL`, `EMB_DIM`, `LLM_MODEL` and `REASONING_EFFORT`. Online commands send input text to those endpoints and may incur charges.

```sh
python -m hyperrag --data ../inputs --online translate "Your network intent"
python -m experiments --data ../inputs run --online --output ../run
```

For the 100 public questions and the matching knowledge corpus, run the following command after configuring model access.

```sh
python -m experiments --data knowledge run --online --intents datatest/intents.json --output ../intent-run
```
 This command sends queries to the configured models and saves predictions and runtime measurements. Slot scoring is a separate command requiring reference annotations.

Use a new external output directory for each run. The comparison uses the same intents, output vocabulary, chat model and translation instructions for all methods.

- **Direct LLM** receives the intent with an empty evidence object.
- **Naive RAG** retrieves text chunks by vector similarity.
- **GraphRAG** retrieves pairwise edges and supporting passages.
- **HyperRAG** uses model-extracted keywords and hypergraph retrieval.
- **Onto-HyperRAG** retrieves ontology-aligned concepts and facts, selects source-linked evidence, verifies the generated frame and aligns requested resources and properties with the retrieved sources.

The three retrieval baselines share a plain index built from source text. Onto-HyperRAG uses a separate index built from source annotations by default. Use `--construction llm` to extract its facts from text. Implementations of the graph baselines follow this project's comparison protocol.

## Retrieval ablations

Run the [ablation experiments](experiments/ablation/README.md) from the project root. These commands use local hashed vectors and require no credentials. The first uses a shared ten-seed budget. The second controls evidence selection on the usual dual-channel retrieval.

```sh
python -m experiments.ablation --panel A --k10
python -m experiments.ablation --panel B
python -m experiments.ablation --variant no-text-rerank --limit 3
```

Use `--help` to list options. See the [Chinese guide](docs/README.zh-CN.md) for the private archive replay. Labels are optional. The default commands produce retrieval diagnostics only.

## Evaluation

**Construction quality** compares source-scoped concepts, unordered primary-edge member sets and directed relations. It also checks edge validity against the schema. Use `--predicted` to supply independently extracted source records with `id`, `concepts` and `hyperedges`. Otherwise the command evaluates the supplied context annotations.

```sh
python -m experiments --data ../inputs construction --reference ../references.json
python -m experiments --data ../inputs score --predictions ../run
```

Both commands emit JSON to standard output. The scoring directory must contain one file per method named `direct_llm.json`, `naive_rag.json`, `graphrag.json`, `hyperrag.json` and `onto_hyperrag.json`. Each record has `id`, `question`, `method`, and a `retrieval` object containing the JSON string `response` and the `evidence` object. Retrieved passages carry `source_context_id` and `text` or `content`.

- **Slot F1** pools distinct intent, slot type and normalized value triples. Five types are scored by complexity, by slot type and overall. State conditions are contextual. Numeric formatting is normalized while preserving comparison operators and units.
- **Retrieval** reports evidence precision, evidence recall, text concept recall and complete evidence rate for intents with reference sources. The common term-gain filter runs only for retrieval scoring. Use `--filter none` to inspect unfiltered retrieval.
- **Uncertainty** uses 10,000 paired, intent-level bootstrap draws stratified by complexity. The report includes 95% percentile intervals for micro F1 and the difference between Onto-HyperRAG and each baseline. Set `--samples` and `--seed` to change the draws.
- **Operational cost** is recorded in the external run directory. It includes build time, index bytes, fresh-process RSS deltas, retrieval and generation latency, and end-to-end timing through verification. Token counts use o200k_base for the final system and user text and visible output. Evidence tokens are the incremental prompt length over an empty evidence object. Provider billing, hidden reasoning and earlier extraction calls are excluded. Change `--memory-repeats` to control repeated index loads.




