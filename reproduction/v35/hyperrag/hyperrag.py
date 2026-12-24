import os
import asyncio
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import partial
from typing import Type, cast

from .chunking import chunking_by_sentence
from .operate import (
    chunking_by_token_size,
    extract_entities,
    hyper_query_lite,
    hyper_query,
    naive_query,
    graph_query,
    llm_query,
)
try:
    from .llm import (
        gpt_4o_mini_complete,
        openai_embedding,
    )
except ImportError:
    async def gpt_4o_mini_complete(*args, **kwargs):
        raise RuntimeError(
            "Default LLM backend is unavailable because optional online dependencies are missing. "
            "Please provide a custom llm_model_func or install the full dependencies."
        )

    async def openai_embedding(*args, **kwargs):
        raise RuntimeError(
            "Default embedding backend is unavailable because optional online dependencies are missing. "
            "Please provide a custom embedding_func or install the full dependencies."
        )

from .storage import (
    JsonKVStorage,
    NanoVectorDBStorage,
    HypergraphStorage,
)


from .utils import (
    EmbeddingFunc,
    compute_mdhash_id,
    limit_async_func_call,
    convert_response_to_json,
    logger,
    set_logger,
    limit_async_gen_call
)
from .base import (
    BaseKVStorage,
    BaseVectorStorage,
    StorageNameSpace,
    QueryParam,
    BaseHypergraphStorage,
)

from .operate import hyper_query_stream, hyper_query_lite_stream, naive_query_stream, llm_query_stream


def always_get_an_event_loop() -> asyncio.AbstractEventLoop:
    try:
        return asyncio.get_event_loop()

    except RuntimeError:
        logger.info("Creating a new event loop in main thread.")
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        return loop


@dataclass
class HyperRAG:
    working_dir: str = field(
        default_factory=lambda: f"./HyperRAG_cache_{datetime.now().strftime('%Y-%m-%d-%H:%M:%S')}"
    )
    # print(working_dir)

    current_log_level = logger.level
    log_level: str = field(default=current_log_level)

    # text chunking
    chunk_token_size: int = 1200
    chunk_overlap_token_size: int = 100
    tiktoken_model_name: str = "gpt-4o-mini"
    chunking_strategy: str = field(default="token", kw_only=True)

    # entity extraction
    entity_extract_max_gleaning: int = 1
    entity_summary_to_max_tokens: int = 500
    entity_additional_properties_to_max_tokens: int = 250
    relation_summary_to_max_tokens: int = 750
    relation_keywords_to_max_tokens: int = 100

    embedding_func: EmbeddingFunc = field(default_factory=lambda: openai_embedding)
    embedding_batch_num: int = 8
    embedding_func_max_async: int = 16

    # LLM
    llm_model_func: callable = gpt_4o_mini_complete  # hf_model_complete#
    # llm_model_name: str = "meta-llama/Llama-3.2-1B-Instruct"  #'meta-llama/Llama-3.2-1B'#'google/gemma-2-2b-it'
    llm_model_name: str = ""
    llm_model_max_token_size: int = 32768
    llm_model_max_async: int = 16
    llm_model_kwargs: dict = field(default_factory=dict)

    llm_model_stream_func: callable = None

    ontology_enabled: bool = False
    ontology: dict = field(default_factory=dict)
    keyword_extraction_mode: str = "llm"
    ontology_fact_source_mode: str = "llm"
    retrieval_channel: str = "dual"
    ontology_rerank_enabled: bool = False
    ontology_rerank_min_score: float = 2.0
    retrieval_evidence_budget: int = 0
    retrieval_high_order_ratio: float = 0.7
    retrieval_dual_channel_min_evidence: int = 0
    retrieval_edge_structural_ratio: float = 1.0
    retrieval_diversity_enabled: bool = True
    retrieval_compact_context: bool = False
    retrieval_slot_evidence_context: bool = False
    pairwise_projection_enabled: bool = True
    generation_max_tokens: int = 1200
    compact_entity_extraction_prompt: bool = False
    skip_graph_index: bool = False

    # storage
    key_string_value_json_storage_cls: Type[BaseKVStorage] = JsonKVStorage
    vector_db_storage_cls: Type[BaseVectorStorage] = NanoVectorDBStorage
    vector_db_storage_cls_kwargs: dict = field(default_factory=dict)
    hypergraph_storage_cls: Type[BaseHypergraphStorage] = HypergraphStorage
    enable_llm_cache: bool = True

    # extension
    addon_params: dict = field(default_factory=dict)
    convert_response_to_json_func: callable = convert_response_to_json

    def _build_global_config(self) -> dict:
        config = asdict(self)
        addon_params = config.get("addon_params") or {}
        if isinstance(addon_params, dict):
            config.update(addon_params)
        return config

    def __post_init__(self):
        if self.chunking_strategy not in {"token", "sentence"}:
            raise ValueError("chunking_strategy must be 'token' or 'sentence'.")
        log_file = os.path.join(self.working_dir, "HyperRAG.log")
        set_logger(log_file)
        logger.setLevel(self.log_level)

        logger.info(f"Logger initialized for working directory: {self.working_dir}")

        config = self._build_global_config()
        _print_config = ",\n  ".join([f"{k} = {v}" for k, v in config.items()])
        logger.debug(f"HyperRAG init with param:\n  {_print_config}\n")

        if not os.path.exists(self.working_dir):
            logger.info(f"Creating working directory {self.working_dir}")
            os.makedirs(self.working_dir)

        self.full_docs = self.key_string_value_json_storage_cls(
            namespace="full_docs", global_config=config
        )

        self.text_chunks = self.key_string_value_json_storage_cls(
            namespace="text_chunks", global_config=config
        )

        self.llm_response_cache = (
            self.key_string_value_json_storage_cls(
                namespace="llm_response_cache", global_config=config
            )
            if self.enable_llm_cache
            else None
        )
        """
            download from hgdb_path
        """
        self.chunk_entity_relation_hypergraph = self.hypergraph_storage_cls(
            namespace="chunk_entity_relation", global_config=config
        )

        self.embedding_func = limit_async_func_call(self.embedding_func_max_async)(
            self.embedding_func
        )

        self.entities_vdb = self.vector_db_storage_cls(
            namespace="entities",
            global_config=config,
            embedding_func=self.embedding_func,
            meta_fields={"entity_name", "entity_type", "source_id", "surface_mentions"},
        )
        self.relationships_vdb = self.vector_db_storage_cls(
            namespace="relationships",
            global_config=config,
            embedding_func=self.embedding_func,
            meta_fields={
                "id_set",
                "arity",
                "relation_level",
                "is_auxiliary",
                "relation_assertions",
                "relation_origins",
                "temporal_observations",
                "source_id",
            },
        )
        self.chunks_vdb = self.vector_db_storage_cls(
            namespace="chunks",
            global_config=config,
            embedding_func=self.embedding_func,
        )

        self.llm_model_func = limit_async_func_call(self.llm_model_max_async)(
            partial(
                self.llm_model_func,
                hashing_kv=self.llm_response_cache,
                **self.llm_model_kwargs,
            )
        )

        if getattr(self, "llm_model_stream_func", None) is not None:
            # 先把 hashing_kv 注入到 stream func（供 openai_complete_stream_if_cache 使用）
            self.llm_model_stream_func = limit_async_gen_call(self.llm_model_max_async)(
                partial(
                    self.llm_model_stream_func,
                    hashing_kv=self.llm_response_cache,
                    **self.llm_model_kwargs,
                )
            )

    def insert(self, string_or_strings):
        loop = always_get_an_event_loop()
        return loop.run_until_complete(self.ainsert(string_or_strings))

    async def ainsert(self, string_or_strings):
        try:
            if isinstance(string_or_strings, (str, dict)):
                string_or_strings = [string_or_strings]

            normalized_docs = []
            for item in string_or_strings:
                if isinstance(item, str):
                    content = item.strip()
                    metadata = {}
                elif isinstance(item, dict):
                    content = str(item.get("text", item.get("content", ""))).strip()
                    metadata = {
                        key: value
                        for key, value in item.items()
                        if key not in {"text", "content"}
                    }
                else:
                    raise TypeError(f"Unsupported document type: {type(item)}")

                if not content:
                    continue
                normalized_docs.append((content, metadata))

            new_docs = {
                compute_mdhash_id(content, prefix="doc-"): {"content": content, **metadata}
                for content, metadata in normalized_docs
            }
            _add_doc_keys = await self.full_docs.filter_keys(list(new_docs.keys()))
            new_docs = {k: v for k, v in new_docs.items() if k in _add_doc_keys}
            if not len(new_docs):
                logger.warning("All docs are already in the storage")
                return
            # ----------------------------------------------------------------------------
            logger.info(f"[New Docs] inserting {len(new_docs)} docs")

            inserting_chunks = {}
            split_document = (
                chunking_by_sentence if self.chunking_strategy == "sentence" else chunking_by_token_size
            )
            for doc_key, doc in new_docs.items():
                chunk_metadata = {
                    key: value
                    for key, value in doc.items()
                    if key != "content"
                }
                parts = split_document(
                    doc["content"],
                    overlap_token_size=self.chunk_overlap_token_size,
                    max_token_size=self.chunk_token_size,
                    tiktoken_model=self.tiktoken_model_name,
                )
                if (
                    self.chunking_strategy == "sentence" and len(parts) > 1
                    and self.ontology_enabled and self.ontology_fact_source_mode != "llm"
                    and any(doc.get(key) for key in ("concepts", "ontology_concepts", "hyperedges", "ontology_hyperedges"))
                ):
                    raise ValueError(
                        f"Source {doc.get('id', doc_key)} spans multiple chunks. "
                        "Split and annotate each passage separately to keep source facts grounded."
                    )
                chunks = {
                    compute_mdhash_id(dp["content"], prefix="chunk-"): {
                        **dp,
                        "full_doc_id": doc_key,
                        **chunk_metadata,
                    }
                    for dp in parts
                }
                inserting_chunks.update(chunks)
            _add_chunk_keys = await self.text_chunks.filter_keys(
                list(inserting_chunks.keys())
            )
            inserting_chunks = {
                k: v for k, v in inserting_chunks.items() if k in _add_chunk_keys
            }
            if not len(inserting_chunks):
                logger.warning("All chunks are already in the storage")
                return
            # ----------------------------------------------------------------------------
            logger.info(f"[New Chunks] inserting {len(inserting_chunks)} chunks")

            await self.chunks_vdb.upsert(inserting_chunks)
            if self.skip_graph_index:
                logger.info("[Graph Index] skipped for chunk-only retrieval mode")
                await self.full_docs.upsert(new_docs)
                await self.text_chunks.upsert(inserting_chunks)
                return
            # ----------------------------------------------------------------------------
            logger.info("[Entity Extraction]...")
            maybe_new_kg = await extract_entities(
                inserting_chunks,
                knowledge_hypergraph_inst=self.chunk_entity_relation_hypergraph,
                entity_vdb=self.entities_vdb,
                relationships_vdb=self.relationships_vdb,
                global_config=self._build_global_config(),
            )
            if maybe_new_kg is None:
                logger.warning("No new entities and relationships found")
                return
            # ----------------------------------------------------------------------------
            self.chunk_entity_relation_hypergraph = maybe_new_kg
            await self.full_docs.upsert(new_docs)
            await self.text_chunks.upsert(inserting_chunks)
        finally:
            await self._insert_done()

    async def _insert_done(self):
        tasks = []
        for storage_inst in [
            self.full_docs,
            self.text_chunks,
            self.llm_response_cache,
            self.entities_vdb,
            self.relationships_vdb,
            self.chunks_vdb,
            self.chunk_entity_relation_hypergraph,
        ]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_done_callback())
        await asyncio.gather(*tasks)

    def query(self, query: str, param: QueryParam = QueryParam()):
        loop = always_get_an_event_loop()
        return loop.run_until_complete(self.aquery(query, param))

    async def aquery(self, query: str, param: QueryParam = QueryParam()):
        config = self._build_global_config()

        if param.mode == "hyper":
            response = await hyper_query(
                query,
                self.chunk_entity_relation_hypergraph,
                self.entities_vdb,
                self.relationships_vdb,
                self.text_chunks,
                param,
                config,
            )
        elif param.mode == "hyper-lite":
            response = await hyper_query_lite(
                query,
                self.chunk_entity_relation_hypergraph,
                self.entities_vdb,
                self.text_chunks,
                param,
                config,
            )
        elif param.mode == "graph":
            response = await graph_query(
                query,
                self.chunk_entity_relation_hypergraph,
                self.entities_vdb,
                self.relationships_vdb,
                self.text_chunks,
                param,
                config,
            )
        elif param.mode == "naive":
            response = await naive_query(
                query,
                self.chunks_vdb,
                self.text_chunks,
                param,
                config,
            )
        elif param.mode == "llm":
            response = await llm_query(
                query,
                param,
                config,
            )
        else:
            raise ValueError(f"Unknown mode {param.mode}")
        await self._query_done()
        return response

    async def astream_query(self, query: str, param: QueryParam = QueryParam()):
        """
        流式查询：返回 async generator（逐 token / 逐块）
        依赖 self.llm_model_stream_func，不提供则抛错。
        """
        if self.llm_model_stream_func is None:
            raise AttributeError("llm_model_stream_func is not set, streaming is unavailable.")

        # 把 stream func 放进 global_config
        cfg = self._build_global_config()
        cfg["llm_model_stream_func"] = self.llm_model_stream_func

        if param.mode == "hyper":
            async for tok in hyper_query_stream(
                    query,
                    self.chunk_entity_relation_hypergraph,
                    self.entities_vdb,
                    self.relationships_vdb,
                    self.text_chunks,
                    param,
                    cfg,
            ):
                yield tok

        elif param.mode == "hyper-lite":
            async for tok in hyper_query_lite_stream(
                    query,
                    self.chunk_entity_relation_hypergraph,
                    self.entities_vdb,
                    self.text_chunks,
                    param,
                    cfg,
            ):
                yield tok

        elif param.mode == "naive":
            async for tok in naive_query_stream(
                    query,
                    self.chunks_vdb,
                    self.text_chunks,
                    param,
                    cfg,
            ):
                yield tok

        elif param.mode == "llm":
            async for tok in llm_query_stream(query, param, cfg):
                yield tok

        else:
            raise ValueError(f"Unknown mode {param.mode}")

        await self._query_done()


    async def _query_done(self):
        tasks = []
        for storage_inst in [self.llm_response_cache]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).query_done_callback())
        await asyncio.gather(*tasks)
