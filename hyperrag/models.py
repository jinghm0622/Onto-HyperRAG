"""Local retrieval checks and OpenAI-compatible model adapters."""

import hashlib
import re
from contextlib import AsyncExitStack, asynccontextmanager

import numpy as np

def hash_embedding(texts: list[str], dim: int) -> np.ndarray:
    vectors = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            index = int(digest[:8], 16) % dim
            sign = -1.0 if int(digest[8:16], 16) % 2 else 1.0
            vectors[row, index] += sign
        norm = np.linalg.norm(vectors[row])
        if norm > 0:
            vectors[row] /= norm
    return vectors


@asynccontextmanager
async def model_functions(runtime, defaults, offline):
    if offline:
        async def hash_embeddings(texts):
            return hash_embedding(texts, defaults["offline_embedding_dim"])

        async def unavailable_chat(*args, **kwargs):
            raise RuntimeError("Chat generation requires an online chat-model profile.")

        yield unavailable_chat, hash_embeddings
        return

    from openai import AsyncOpenAI

    if not all(runtime.get(key) for key in ("emb_api_key", "emb_model", "emb_dim")):
        raise ValueError("Configure the embedding endpoint, model and dimension via EMB_API_KEY, EMB_BASE_URL, EMB_MODEL and EMB_DIM.")

    async with AsyncExitStack() as stack:
        embedding_client = await stack.enter_async_context(AsyncOpenAI(
            api_key=runtime["emb_api_key"], base_url=runtime["emb_base_url"], timeout=45, max_retries=1,
        ))
        chat_client = None
        if runtime["llm_api_key"]:
            chat_client = await stack.enter_async_context(AsyncOpenAI(
                api_key=runtime["llm_api_key"], base_url=runtime["llm_base_url"], timeout=50, max_retries=1,
            ))

        async def chat(prompt, system_prompt=None, history_messages=(), hashing_kv=None, max_tokens=None):
            if chat_client is None:
                raise ValueError("Configure the chat-model endpoint and local credentials via LLM_API_KEY and LLM_BASE_URL.")
            messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
            messages.extend(history_messages)
            messages.append({"role": "user", "content": prompt})
            model = runtime["llm_model"]
            extra = {}
            if runtime.get("reasoning_effort"):
                extra["reasoning_effort"] = runtime["reasoning_effort"]
            if system_prompt and system_prompt.startswith("Translate the network intent."):
                extra["response_format"] = {"type": "json_object"}
            response = await chat_client.chat.completions.create(
                model=model,
                messages=messages,
                max_completion_tokens=max_tokens or defaults["extraction_max_completion_tokens"],
                **extra,
            )
            if not re.fullmatch(rf"{re.escape(model)}(?:-\d{{4}}-\d{{2}}-\d{{2}})?", response.model or ""):
                raise RuntimeError(f"The endpoint reported model {response.model!r} for {model}.")
            choice = response.choices[0]
            if not choice.message.content and extra:
                raise RuntimeError(f"Empty model output. Finish reason: {choice.finish_reason}.")
            return choice.message.content or ""

        async def embed(texts):
            response = await embedding_client.embeddings.create(model=runtime["emb_model"], input=texts)
            vectors = np.asarray(
                [item.embedding for item in sorted(response.data, key=lambda item: item.index)],
                dtype=np.float32,
            )
            if vectors.shape != (len(texts), runtime["emb_dim"]) or not np.isfinite(vectors).all():
                raise RuntimeError(f"Unexpected embedding dimensions or values: {vectors.shape}.")
            return vectors

        yield chat, embed
