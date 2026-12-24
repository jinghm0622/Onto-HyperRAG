"""Panel A. Reuse channel results, incidence expansion and evidence fusion."""

from dataclasses import replace

from hyperrag import operate as op
from .evidence_selection import select

VARIANTS = ("node-only", "edge-only", "combined-index", "full")


class BoundedIncidence:
    """V3.5 K=10 control. Keep up to two incident edges per selected node."""

    def __init__(self, graph, concepts):
        self.graph = graph
        self.concepts = concepts

    def __getattr__(self, name):
        return getattr(self.graph, name)

    async def get_nbr_e_of_vertex(self, name):
        incident = await self.graph.get_nbr_e_of_vertex(name)
        unique = {tuple(sorted(edge)) for edge in incident or []}
        return sorted(unique, key=lambda m: (
            -len(self.concepts.intersection(m)) / len(self.concepts.union(m)), m))[:2]


class Seeds:
    def __init__(self, rows):
        self.rows = rows

    async def query(self, query, top_k):
        return self.rows[:top_k]


async def combined(rag, query, limit):
    # The global top k of the union is contained in the top k of each block.
    rows = []
    for tag, store in enumerate((rag.entities_vdb, rag.relationships_vdb)):
        rows.extend((tag, r) for r in await store.query(query, top_k=limit))
    rows.sort(key=lambda x: (x[1]["distance"], x[0], x[1]["id"]))
    return tuple(Seeds([r for tag, r in rows[:limit] if tag == kind]) for kind in (0, 1))


class QueryPool:
    """Create one instance per intent. Never share candidates between intents."""

    def __init__(self, rag, matched=False, k10=False):
        self.rag = rag
        self.ontology = rag.ontology
        self.text_chunks = rag.text_chunks
        self.config = rag._build_global_config()
        self.config['ontology'] = self.ontology
        self.matched = matched
        self.k10 = k10
        if k10:
            self.config["retrieval_text_query_concept_filter"] = False
        self.cache = {}
        self.query = None

    async def candidates(self, query, param, variant):
        if self.query is not None and query != self.query:
            raise ValueError("A candidate pool belongs to one intent.")
        self.query = query
        cfg, rag = self.config, self.rag
        graph = rag.chunk_entity_relation_hypergraph
        nq, eq = op._extract_rule_based_query_keywords(query, cfg, include_relations=True)
        ns, es = rag.entities_vdb, rag.relationships_vdb
        pooled = variant == "combined-index"
        single = variant in ("node-only", "edge-only")
        node_graph = graph
        if self.k10:
            nq = eq = query
            param = replace(param, top_k=10 if single or pooled else 5)
            concepts = set(op.extract_ontology_concepts(query, self.ontology))
            concepts.update(op._infer_query_service_hints(query, self.ontology))
            node_graph = BoundedIncidence(graph, concepts)
        elif self.matched and (single or pooled):
            param = replace(param, top_k=2 * param.top_k)
        if pooled:
            nq = eq = query
            ns, es = await combined(rag, query, param.top_k)
        node_cfg = dict(cfg, policy_aware_retrieval=False) if pooled and not self.k10 else cfg
        node_param = replace(param, top_k=len(ns.rows)) if pooled and self.k10 else param
        nodes, edges = {}, {}
        if variant != "edge-only" and nq and node_param.top_k:
            key = ("node", pooled, param.top_k)
            if key not in self.cache:
                self.cache[key] = await op._build_entity_query_context(
                    nq, node_graph, ns, self.text_chunks, node_param, node_cfg) or {}
            nodes = self.cache[key]
        if variant != "node-only" and eq:
            key = ("edge", pooled, param.top_k)
            if key not in self.cache:
                self.cache[key] = await op._build_relation_query_context(
                    eq, graph, rag.entities_vdb, es, self.text_chunks, param, cfg) or {}
            edges = self.cache[key]
        self.seeds = (len(nodes.get("entities", [])), len(edges.get("hyperedges", [])))
        return op.merge_channel_contexts(nodes, edges, cfg)

    async def aquery(self, query, param):
        raw = await self.candidates(query, param, self.variant)
        variant = "initial" if self.k10 and self.variant in VARIANTS else self.variant
        return select(variant, query, raw, self.config)
