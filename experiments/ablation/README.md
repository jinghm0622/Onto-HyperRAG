# Retrieval ablations

Run from the [project root](../../README.md). The [CLI](__main__.py) defaults to the 100 public questions and the annotated knowledge base. No chat model is called. Omitting `--output` prints a summary without saving traces. Index caches are kept outside the checkout.

## Panel A · Retrieval architecture

| Variant | Change |
| --- | --- |
| `node-only` | Retrieve nodes and expand them to incident hyperedges and their sources. |
| `edge-only` | Retrieve edges and recover member nodes and sources. |
| `combined-index` | Rank both vector blocks with one shared query and apply a global top-k cutoff before expansion. |
| `full` | Retrieve both channels and merge their evidence. |

[Architecture implementation](retrieval_architecture.py) follows the original channel controls and the optional V3.5 quota audit. The combined search computes a pooled ranking over both stores. It does not build a third persistent index or measure the cost of one.

- `--panel A --k10` follows the quota audit in `v35_quota_audit.py` and `v35_bounded_incidence.py`. Use one common query, ten seeds per single or combined search, five per channel for dual retrieval, up to two incident edges per seed node by Jaccard overlap, and original eligible text and edge order. Disable the text concept gate and keep exact-service priority within the chosen node quota.
- `--panel A` follows the standard retrieval pipeline. Single and pooled searches use up to 20 seeds. Dual retrieval uses up to 20 per channel. The pooled control uses a common query without exact-service insertion.
- `--panel A --matched` increases single and pooled limits to 40, matching the maximum dual total. The final budget remains six passages and ten edges.

## Panel B · Evidence selection

[Selection implementation](evidence_selection.py) follows `v35_fig3c_table_b.py`, `v35_ontology_components.py` and `v35_fusion_controls.py`. These controls share the same candidate pool per intent. Joint-service applicability checks remain active.

| Variant | Change |
| --- | --- |
| `no-service-filter` | Remove the service eligibility gate inside passage selection. |
| `no-text-rerank` | Restore merge order among eligible passages, retaining the channel quotas. |
| `no-edge-rerank` | Restore initial retrieval order among eligible edges. |
| `no-all` | Apply all three changes together. |
| `full` | Keep service filtering and both ranking steps. |

With no panel selected, the standard A and B controls share one full run. The K=10 control and the standard full run have different settings. Compare variants against the full run of the same protocol.

## Examples

```sh
python -m experiments.ablation --help
python -m experiments.ablation --panel A --k10 --output ../architecture-run
python -m experiments.ablation --panel B --filter term_gain --output ../selection-run
python -m experiments.ablation --variant combined-index --limit 3
```

The offline default uses hashed vectors for functional testing. `--online` sends text to the configured embedding API and may incur charges. `--archive ../Hyper-RAG` reuses a local original V3.5 index and private cached query vectors. Use a matching cached tokenizer. No historical scores or predictions are read. The archived index is checked against its original digest and copied to temporary storage. These private caches are excluded from the project.

[Traces](runner.py) contain IDs, seed counts, retained nodes, source IDs and ordered edge memberships. Pass a new directory outside the checkout to save per-variant JSON and a summary. The optional `--filter term_gain` retains passages that add query terms after packing and drops unsupported edges. It does not refill the budget.

## Optional private scoring

```sh
python -m experiments.ablation --panel B --references ../private/questions.json --edge-references ../private/reference.json
```

[Metrics](metrics.py) use labels after retrieval only. Input questions must have matching IDs and text. The external question array requires `id`, `question`, `complexity`, `gold_concepts` and `gold_context_ids`. HNR pools retrieved node hits over reference concepts. EP, ER and CER use intents with reference sources. Hard CER restricts that set to Hard intents. The optional edge file holds an array or a `records` array with `intent_id` and `expected_edges`. Each expected edge contains `source_context_id` and `members`. HC@10 pools exact source and member-set hits. Binary nDCG@10 averages over intents with reference edges. Scores use percentages. Missing denominators yield null. No Slot F1 is computed.
