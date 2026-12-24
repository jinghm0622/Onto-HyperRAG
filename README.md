# Onto-HyperRAG

*Ontology-Guided Hypergraph Retrieval-Augmented Generation for Intent Translation*

**Repository maintainer** · Huimin Jing

Onto-HyperRAG translates natural-language intents into structured network requirements. An ontology guides a language model in extracting concepts, factual blocks and directed relations from network documents. Onto-HyperRAG builds an intent hypergraph and retrieves evidence through separate hypernode and hyperedge channels to guide translation.

[English guide](docs/README.md) · [中文指南](docs/README.zh-CN.md) · [Source code](onto-hyperrag/) · [Commands](docs/commands.md)

[![Onto-HyperRAG architecture showing ontology design, hypergraph construction, dual-channel retrieval, and evidence-guided translation](docs/fig1-onto-hyperrag.png)](docs/fig1-onto-hyperrag.png)

*Fig. 1. From network knowledge to evidence-guided intent translation.*

## Automatic hypergraph construction and intent translation

From the project root, install the dependencies with Python 3.10.

```sh
python -m pip install -r requirements.txt
```

Configure the [model and embedding endpoints](docs/commands.md#model-backed-translation-and-comparison). The commands below send source text and queries to those services and may incur charges.

**Offline knowledge construction.** Before processing user intents, extract facts from the network corpus and build the hypergraph and its two vector indexes. The `--online` flag enables API calls during this preparation stage.

```sh
python -m hyperrag --data knowledge --online --construction llm build
```

**Online intent translation.** For the intent in Fig. 1, the retrieval module searches the indexes and selects evidence. The LLM uses that evidence to generate structured network requirements.

```sh
python -m hyperrag --data knowledge --online --construction llm translate "Prioritize emergency traffic and reroute video under congestion."
```

## Resources

- [Knowledge corpus](knowledge/contexts.json) · [Ontology](knowledge/ontology.json) · [Schema](knowledge/schema.json)
- [100 user intents](datatest/intents.json) contain IDs and questions only. Scoring requires separate reference annotations.
- [Configuration](reproduction/README.md) · [Evaluation](docs/commands.md#evaluation) · [Ablations](experiments/ablation/README.md)
- [Conda environment](environment.yml) · [Tests](tests/) · [Citation](CITATION.cff)

This project extends iMoonLab/Hyper-RAG under the [Apache License 2.0](LICENSE).
