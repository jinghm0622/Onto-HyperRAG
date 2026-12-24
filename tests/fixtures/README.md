# Synthetic network examples

[Walkthrough](../../docs/README.md) · [中文指南](../../docs/README.zh-CN.md)

These fictional examples exercise the file formats and pipeline. They contain no research records, model predictions or measured scores.

| Intent | Task | Supporting source |
| --- | --- | --- |
| `demo-easy` | Apply a qualitative delivery requirement | `demo-path` |
| `demo-medium` | Look up two numerical limits | `demo-limits` |
| `demo-hard` | Coordinate two services during an outage | `demo-failover` |

- [contexts.json](contexts.json), [ontology.json](ontology.json) and [schema.json](schema.json) supply the knowledge and validation rules.
- [intents.json](intents.json) contains only IDs and input questions.
- [reference/questions.json](reference/questions.json) supplies complexity labels, target frames and source IDs for scoring.
- [reference/construction.json](reference/construction.json) mirrors the source annotations to check parsing and schema consistency. It cannot measure independent extraction accuracy.

From the project root, run the offline construction check.

```sh
python -m experiments --data tests/fixtures construction --reference tests/fixtures/reference/construction.json
```

Use a separate directory outside the repository for your own inputs. Files with these exact sample names are visible to Git.
