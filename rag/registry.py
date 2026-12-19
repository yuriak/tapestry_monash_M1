"""Import the requested stage only."""
from importlib import import_module

_MODULES = {
    ("rewrite", "identity"): "rewrite.identity",
    ("rewrite", "llama_qreason"): "rewrite.llama_qreason",
    ("retrieve", "dense"): "retrieve.dense",
    ("rerank", "qwen3"): "rerank.qwen3",
    ("rerank", "qreason_rerank"): "rerank.qreason",
    ("context", "stuff"): "context.builders",
    ("generate", "vllm"): "generate.vllm",
    ("aggregate", "passthrough"): "aggregate.aggregators",
}
_REGISTRY = {}


def register(kind, name):
    def add(cls):
        if (kind, name) in _REGISTRY:
            raise ValueError(f"Duplicate stage {kind}/{name}")
        _REGISTRY[kind, name] = cls
        return cls
    return add


def get(kind, name):
    key = kind, name
    if key not in _MODULES:
        raise ValueError(f"Unsupported stage {kind}/{name}")
    import_module("." + _MODULES[key], __package__)
    return _REGISTRY[key]
