"""Keep the Python name hyperrag for the hyphenated onto-hyperrag source directory."""

from pathlib import Path

if __name__ == "__main__":
    from runpy import run_module

    run_module("hyperrag.__main__", run_name="__main__")
else:
    __path__ = [str(Path(__file__).resolve().with_name("onto-hyperrag"))]
    __spec__.submodule_search_locations = __path__
    from hyperrag.hyperrag import HyperRAG, QueryParam
