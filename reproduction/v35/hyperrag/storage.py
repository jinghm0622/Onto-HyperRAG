import asyncio
import html
import os
from dataclasses import dataclass
from typing import Any, Union, cast, List, Set, Tuple, Optional, Dict
import numpy as np
try:
    from nano_vectordb import NanoVectorDB
except ImportError:
    NanoVectorDB = None
try:
    from hyperdb import HypergraphDB
except ImportError:
    HypergraphDB = None
from .utils import load_json, logger, write_json
from .base import (
    BaseKVStorage,
    BaseVectorStorage,
    BaseHypergraphStorage
)


class LocalNanoVectorDB:
    def __init__(self, embedding_dim, storage_file=None):
        self.embedding_dim = embedding_dim
        self.storage_file = storage_file
        self._data = {}
        if self.storage_file and os.path.exists(self.storage_file):
            raw = load_json(self.storage_file) or {}
            for key, value in raw.items():
                self._data[key] = {
                    **value,
                    "__vector__": np.array(value["__vector__"], dtype=np.float32),
                }

    def upsert(self, datas):
        for item in datas:
            stored = dict(item)
            stored["__vector__"] = np.array(item["__vector__"], dtype=np.float32)
            self._data[item["__id__"]] = stored
        return datas

    def query(self, query, top_k=5, better_than_threshold=0.2):
        results = []
        query_vec = np.array(query, dtype=np.float32)
        query_norm = np.linalg.norm(query_vec)
        for item in self._data.values():
            vector = item["__vector__"]
            denom = (query_norm * np.linalg.norm(vector))
            similarity = float(np.dot(query_vec, vector) / denom) if denom else 0.0
            if similarity >= better_than_threshold:
                results.append({**item, "__metrics__": 1.0 - similarity})
        results.sort(key=lambda x: x["__metrics__"])
        return results[:top_k]

    def save(self):
        if not self.storage_file:
            return
        serializable = {
            key: {
                **value,
                "__vector__": value["__vector__"].tolist(),
            }
            for key, value in self._data.items()
        }
        write_json(serializable, self.storage_file)


class LocalHypergraphDB:
    def __init__(self):
        self.vertices = {}
        self.edges = {}

    @property
    def num_v(self):
        return len(self.vertices)

    @property
    def num_e(self):
        return len(self.edges)

    @property
    def all_v(self):
        return self.vertices

    @property
    def all_e(self):
        return self.edges

    @staticmethod
    def _edge_key(e_tuple):
        return tuple(sorted(e_tuple))

    def save(self, file_name):
        write_json(
            {
                "vertices": self.vertices,
                "edges": [
                    {"nodes": list(key), "data": value}
                    for key, value in self.edges.items()
                ],
            },
            file_name,
        )

    def load(self, file_name):
        data = load_json(file_name) or {}
        self.vertices = data.get("vertices", {})
        self.edges = {
            self._edge_key(edge["nodes"]): edge.get("data", {})
            for edge in data.get("edges", [])
        }

    def has_v(self, v_id):
        return v_id in self.vertices

    def has_e(self, e_tuple):
        return self._edge_key(e_tuple) in self.edges

    def v(self, v_id):
        return self.vertices.get(v_id)

    def e(self, e_tuple):
        return self.edges.get(self._edge_key(e_tuple), [])

    def add_v(self, v_id, v_data=None):
        self.vertices[v_id] = v_data or {}
        return self.vertices[v_id]

    def add_e(self, e_tuple, e_data=None):
        self.edges[self._edge_key(e_tuple)] = e_data or {}
        return self.edges[self._edge_key(e_tuple)]

    def remove_v(self, v_id):
        self.vertices.pop(v_id, None)
        self.edges = {
            key: value for key, value in self.edges.items() if v_id not in key
        }

    def remove_e(self, e_tuple):
        self.edges.pop(self._edge_key(e_tuple), None)

    def degree_v(self, v_id):
        return sum(1 for edge in self.edges if v_id in edge)

    def degree_e(self, e_tuple):
        return len(self._edge_key(e_tuple))

    def nbr_e_of_v(self, v_id):
        return [edge for edge in self.edges if v_id in edge]

    def nbr_v_of_e(self, e_tuple):
        return list(self._edge_key(e_tuple))

    def nbr_v(self, v_id):
        neighbors = set()
        for edge in self.nbr_e_of_v(v_id):
            neighbors.update(edge)
        neighbors.discard(v_id)
        return list(neighbors)


@dataclass
class JsonKVStorage(BaseKVStorage):
    def __post_init__(self):
        working_dir = self.global_config["working_dir"]
        self._file_name = os.path.join(working_dir, f"kv_store_{self.namespace}.json")
        self._data = load_json(self._file_name) or {}
        logger.info(f"Load KV {self.namespace} with {len(self._data)} data")

    async def all_keys(self) -> list[str]:
        return list(self._data.keys())

    async def index_done_callback(self):
        write_json(self._data, self._file_name)

    async def get_by_id(self, id):
        return self._data.get(id, None)

    async def get_by_ids(self, ids, fields=None):
        if fields is None:
            return [self._data.get(id, None) for id in ids]
        return [
            (
                {k: v for k, v in self._data[id].items() if k in fields}
                if self._data.get(id, None)
                else None
            )
            for id in ids
        ]

    async def filter_keys(self, data: list[str]) -> set[str]:
        return set([s for s in data if s not in self._data])

    async def upsert(self, data: dict[str, dict]):
        left_data = {k: v for k, v in data.items() if k not in self._data}
        self._data.update(left_data)
        return left_data

    async def drop(self):
        self._data = {}


@dataclass
class NanoVectorDBStorage(BaseVectorStorage):
    cosine_better_than_threshold: float = 0.2

    def __post_init__(self):
        self._client_file_name = os.path.join(
            self.global_config["working_dir"], f"vdb_{self.namespace}.json"
        )
        self._max_batch_size = self.global_config["embedding_batch_num"]
        client_cls = NanoVectorDB or LocalNanoVectorDB
        self._metrics_are_similarity = NanoVectorDB is not None
        self._client = client_cls(
            self.embedding_func.embedding_dim, storage_file=self._client_file_name
        )
        if NanoVectorDB is None:
            logger.info(
                f"nano_vectordb is unavailable; using LocalNanoVectorDB for namespace {self.namespace}"
            )
        self.cosine_better_than_threshold = self.global_config.get(
            "cosine_better_than_threshold", self.cosine_better_than_threshold
        )

    async def upsert(self, data: dict[str, dict]):
        logger.info(f"Inserting {len(data)} vectors to {self.namespace}")
        if not len(data):
            logger.warning("You insert an empty data to vector DB")
            return []
        list_data = [
            {
                "__id__": k,
                **{k1: v1 for k1, v1 in v.items() if k1 in self.meta_fields},
            }
            for k, v in data.items()
        ]
        contents = [v["content"] for v in data.values()]
        batches = [
            contents[i : i + self._max_batch_size]
            for i in range(0, len(contents), self._max_batch_size)
        ]
        embeddings_list = await asyncio.gather(
            *[self.embedding_func(batch) for batch in batches]
        )
        embeddings = np.concatenate(embeddings_list)
        for i, d in enumerate(list_data):
            d["__vector__"] = embeddings[i]
        results = self._client.upsert(datas=list_data)
        return results

    async def query(self, query: str, top_k=5):
        embedding = await self.embedding_func([query])
        embedding = embedding[0]
        results = self._client.query(
            query=embedding,
            top_k=top_k,
            better_than_threshold=self.cosine_better_than_threshold,
        )
        normalized_results = []
        for dp in results:
            raw_metric = float(dp["__metrics__"])
            similarity = (
                raw_metric if self._metrics_are_similarity else 1.0 - raw_metric
            )
            normalized_results.append(
                {
                    **dp,
                    "id": dp["__id__"],
                    "similarity": similarity,
                    "distance": 1.0 - similarity,
                }
            )
        results = normalized_results
        return results

    async def index_done_callback(self):
        self._client.save()


@dataclass
class HypergraphStorage(BaseHypergraphStorage):

    @staticmethod
    def load_hypergraph(file_name):
        if os.path.exists(file_name):
            hypergraph_cls = HypergraphDB or LocalHypergraphDB
            pre_hypergraph = hypergraph_cls()
            pre_hypergraph.load(file_name)
            return pre_hypergraph
        return None

    @staticmethod
    def write_hypergraph(hypergraph, file_name):
        logger.info(
            f"Writing hypergraph with {hypergraph.num_v} vertices, {hypergraph.num_e} hyperedges"
        )
        hypergraph.save(file_name)

    def __post_init__(self):
        self._hgdb_file = os.path.join(
            self.global_config["working_dir"], f"hypergraph_{self.namespace}.hgdb"
        )
        preloaded_hypergraph = HypergraphStorage.load_hypergraph(self._hgdb_file)
        if preloaded_hypergraph is not None:
            logger.info(
                f"Loaded hypergraph from {self._hgdb_file} with {preloaded_hypergraph.num_v} vertices, {preloaded_hypergraph.num_e} hyperedges"
            )
        hypergraph_cls = HypergraphDB or LocalHypergraphDB
        self._hg = preloaded_hypergraph or hypergraph_cls()
        if HypergraphDB is None:
            logger.info(
                f"hyperdb is unavailable; using LocalHypergraphDB for namespace {self.namespace}"
            )

    async def index_done_callback(self):
        HypergraphStorage.write_hypergraph(self._hg, self._hgdb_file)

    async def has_vertex(self, v_id: Any) -> bool:
        return self._hg.has_v(v_id)

    async def has_hyperedge(self, e_tuple: Union[List, Set, Tuple]) -> bool:
        return self._hg.has_e(e_tuple)

    async def get_vertex(self, v_id: str, default: Any = None) :
        return self._hg.v(v_id)

    async def get_hyperedge(self, e_tuple: Union[List, Set, Tuple], default: Any = None) :
        return self._hg.e(e_tuple)

    async def get_all_vertices(self):
        return self._hg.all_v

    async def get_all_hyperedges(self):
        return self._hg.all_e

    async def get_num_of_vertices(self):
        return self._hg.num_v

    async def get_num_of_hyperedges(self):
        return self._hg.num_e

    async def upsert_vertex(self, v_id: Any, v_data: Optional[Dict] = None) :
        return self._hg.add_v(v_id, v_data)

    async def upsert_hyperedge(self, e_tuple: Union[List, Set, Tuple], e_data: Optional[Dict] = None) :
        return self._hg.add_e(e_tuple, e_data)

    async def remove_vertex(self, v_id: Any) :
        return self._hg.remove_v(v_id)

    async def remove_hyperedge(self, e_tuple: Union[List, Set, Tuple]) :
        return self._hg.remove_e(e_tuple)

    async def vertex_degree(self, v_id: Any) -> int:
        return self._hg.degree_v(v_id)

    async def hyperedge_degree(self, e_tuple: Union[List, Set, Tuple]) -> int:
        return self._hg.degree_e(e_tuple)

    async def get_nbr_e_of_vertex(self, v_id: Any) -> List:
        """
            Return the incident hyperedges of the vertex.
        """
        return self._hg.nbr_e_of_v(v_id)

    async def get_nbr_v_of_hyperedge(self, e_tuple: Union[List, Set, Tuple]) -> List:
        """
            Return the incident vertices of the hyperedge.
        """
        return self._hg.nbr_v_of_e(e_tuple)

    async def get_nbr_v_of_vertex(self, v_id: Any, exclude_self=True) -> list:
        """
            Return the neighbors of the vertex.
        """
        return self._hg.nbr_v(v_id)
