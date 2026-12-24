# Onto-HyperRAG

*Ontology-Guided Hypergraph Retrieval-Augmented Generation for Intent Translation*

**Repository maintainer** · Huimin Jing

Onto-HyperRAG translates natural-language intents into structured network requirements. The framework aligns network concepts with a domain ontology, retrieves hypernodes and hyperedges through two channels, and provides a language model with structured evidence and source references.

[English guide](docs/README.md) · [中文指南](docs/README.zh-CN.md) · [Source code](onto-hyperrag/) · [Commands](docs/commands.md)

[![Onto-HyperRAG architecture showing ontology design, hypergraph construction, dual-channel retrieval, and evidence-guided translation](docs/fig1-onto-hyperrag.png)](docs/fig1-onto-hyperrag.png)

*Fig. 1. From network knowledge to evidence-guided intent translation.*

## Quick start

Run from the repository root with Python 3.10. The offline example builds a hypergraph from annotated sources and retrieves evidence using local hashed vectors. No API key is required.

```sh
python -m pip install -r requirements.txt
python -m hyperrag --data knowledge build
python -m hyperrag --data knowledge retrieve "Which protection policies apply to factory control traffic?"
```

For model-backed translation, configure the [API endpoints](docs/commands.md#model-backed-translation-and-comparison) before running the following command. It sends data to your configured providers and may incur charges.

```sh
python -m hyperrag --data knowledge --online translate "Which protection policies apply to factory control traffic?"
```

## Resources

- [Knowledge corpus](knowledge/contexts.json) · [Ontology](knowledge/ontology.json) · [Schema](knowledge/schema.json)
- [100 user intents](datatest/intents.json) contain IDs and questions only. Scoring requires separate reference annotations.
- [Configuration](reproduction/README.md) · [Evaluation](docs/commands.md#evaluation) · [Ablations](experiments/ablation/README.md)
- [Conda environment](environment.yml) · [Tests](tests/) · [Citation](CITATION.cff)

This project extends iMoonLab/Hyper-RAG under the [Apache License 2.0](LICENSE).
