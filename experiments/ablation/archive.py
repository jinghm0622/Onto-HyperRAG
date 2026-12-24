"""Read the frozen V3.5 index and vectors without loading predictions or labels."""

from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from hyperrag import utils
from hyperrag.__main__ import KNOWLEDGE, ROOT, load_knowledge, load_profile, read_json
from hyperrag.index import build_rag

INDEX = "42be0271780978697ea43dc34211c9497614bbb038e3d58d103258ec56b0a64d"
CONTRACT = "b4ce6ebae7451a74ee7247051851fd9a364f950fa415be3021a06df7102ea209"
RUN = "outputs/v35_e2e/gpt-5.5-none/policy_aware/strict_fields/constraint_vocabulary/annotations"


@asynccontextmanager
async def archived_index(args):
    if args.data.resolve() != KNOWLEDGE or args.online or args.threshold is not None:
        raise ValueError("Use the original knowledge and threshold with --archive, without --online.")
    folder = args.archive / RUN / "indexes/onto"
    index = folder / "index.json"
    if sha256(index.read_bytes()).hexdigest() != INDEX:
        raise ValueError("Unexpected archived index manifest.")
    manifest = read_json(index)
    vectors = args.archive / "caches/v35_query_vectors" / CONTRACT[:20]
    settings_file = folder / "replay_settings.json"
    if not settings_file.is_file():
        raise ValueError("Archive replay requires replay_settings.json beside index.json.")
    settings = read_json(settings_file)
    for name, digest in settings["data_sha256"].items():
        if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Bundled input changed: {name}")
    profile = load_profile(KNOWLEDGE)
    profile["deployment_defaults"]["cosine_threshold"] = settings["generation"]["cosine_threshold"]
    contexts, ontology, schema = load_knowledge(KNOWLEDGE)
    if utils.tiktoken is None:
        raise RuntimeError("The archive requires tiktoken and its cached tokenizer.")
    utils.ENCODER = utils.tiktoken.encoding_for_model(profile["deployment_defaults"]["tokenizer"])

    async def embed(texts):
        result = []
        for text in texts:
            key = sha256(text.encode()).hexdigest()
            entry = read_json(vectors / (key + ".json"))
            vec = np.asarray(entry["vector"], dtype="<f4")
            if (entry["contract"] != CONTRACT or entry["query_sha256"] != key
                    or vec.shape != (1536,) or not np.isfinite(vec).all()
                    or sha256(vec.tobytes()).hexdigest() != entry["vector_sha256"]):
                raise ValueError("Invalid cached query vector.")
            result.append(vec)
        return np.stack(result)

    async def blocked(*args, **kwargs):
        raise RuntimeError("No generation during replay.")

    with TemporaryDirectory() as tmp:
        for name, digest in manifest["files"].items():
            dest = Path(tmp) / name
            shutil.copyfile(folder / manifest["name"] / name, dest)
            if sha256(dest.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Archived index changed: {name}")
        rag = build_rag(Path(tmp), ontology, schema, profile, settings["generation"], blocked, embed)
        yield rag, profile
