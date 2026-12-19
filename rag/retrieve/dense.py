"""Normalized dense retrieval with a scoped corpus cache."""
import json
import time

import numpy as np

from ..io import doc_text, load_corpus, read_jsonl, save_npy, stable_hash, write_json, write_jsonl
from ..models import resolve_model
from ..registry import register
from .common import hits, partition

def corpus_cache(cfg, ctx):
    """(settings, folder) of the corpus vectors."""
    # Everything that changes the document vectors is part of the corpus cache key.
    settings = {k: cfg.get(k, d) for k, d in (("model", None), ("revision", None), ("dim", None), ("max_length", None),
                ("normalize", True), ("doc_prompt", ""), ("model_kwargs", {}), ("tokenizer_kwargs", {}))}
    return settings, ctx["cache"] / "corpus_emb" / ctx["dataset"] / stable_hash({**settings, "corpus": ctx["data_sig"]["corpus"]}, 64)


@register("retrieve", "dense")
class DenseRetriever:
    resource = "embed"

    def run(self, inputs, cfg):
        ctx = cfg["_ctx"]
        for key in ("model", "query_prompt"):
            if key not in cfg:
                raise ValueError(f"dense retriever needs `{key}`")
        query_prompt = cfg["query_prompt"]
        if "{instruction}" in query_prompt:
            if not cfg.get("instruction"):
                raise ValueError("query_prompt uses {instruction} but no `instruction` is set")
            query_prompt = query_prompt.format(instruction=cfg["instruction"])
        self.cfg, self.model, self.stats = cfg, None, {}
        corpus = list(load_corpus(ctx["corpus"]).values())
        settings, corpus_dir = corpus_cache(cfg, ctx)
        doc_emb = self._corpus(corpus_dir, corpus, settings)

        texts = [q["search_query"] for q in inputs]
        key = stable_hash({**settings, "query_prompt": query_prompt, "queries": texts, "rewrite": ctx["rewrite_cfg"]}, 64)
        q_dir = ctx["cache"] / "query_emb" / ctx["dataset"] / ctx["dataset_cfg"].get("split", "test") / key
        if (q_dir / "manifest.json").exists():
            q_emb = np.load(q_dir / "embeddings.npy")
        else:
            t0 = time.time()
            q_emb = self._encode(texts, prompt=query_prompt)
            q_dir.mkdir(parents=True, exist_ok=True)
            save_npy(q_dir / "embeddings.npy", q_emb)
            write_jsonl(q_dir / "ids.jsonl", [{"qid": q["qid"], "meta": q["meta"]} for q in inputs])
            model = self._load_model()
            truncated = sum(len(model.tokenizer(t).input_ids) > model.max_seq_length for t in texts)
            write_json(q_dir / "manifest.json", {**settings, "query_prompt": query_prompt, "rewrite": ctx["rewrite_cfg"],
                                                 "encode_time_s": round(time.time() - t0, 2),
                                                 "truncation_rate": truncated / max(len(texts), 1)})
        self.stats["query_cache"] = str(q_dir)
        self.stats["query_truncation_rate"] = json.loads((q_dir / "manifest.json").read_text())["truncation_rate"]

        top_n, doc_ids, out = cfg.get("top_n", 100), [d["doc_id"] for d in corpus], [None] * len(inputs)
        for value, qi, di in partition(inputs, corpus, ctx["dataset_cfg"]):
            sub = doc_emb if value is None else doc_emb[di]  # no filter: avoid copying the whole matrix
            results = search(q_emb[qi], sub, top_n) if di else [([], [])] * len(qi)
            for i, (scores, idx) in zip(qi, results):
                out[i] = {"qid": inputs[i]["qid"], "hits": hits([doc_ids[j] for j in di], scores, idx)}
        return out

    def _load_model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            cfg = self.cfg
            model, revision = resolve_model(cfg)
            self.model = SentenceTransformer(
                model, revision=revision, truncate_dim=cfg.get("dim"),
                model_kwargs=cfg.get("model_kwargs", {}), tokenizer_kwargs=cfg.get("tokenizer_kwargs", {}))
            if cfg.get("max_length"):  # unset = the model's own default (sentence_bert_config.json)
                self.model.max_seq_length = cfg["max_length"]
        return self.model

    def _encode(self, texts, prompt: str):
        # Always an explicit string: prompt=None would let a model's default_prompt_name apply to documents too.
        return self._load_model().encode(
            texts, prompt=prompt, batch_size=self.cfg.get("batch_size", 16), convert_to_numpy=True,
            normalize_embeddings=self.cfg.get("normalize", True), show_progress_bar=True).astype(np.float32)

    def _save(self, d, docs, settings):
        d.mkdir(parents=True, exist_ok=True)
        save_npy(d / "embeddings.npy", self._encode([doc_text(x) for x in docs], prompt=self.cfg.get("doc_prompt", "")))
        write_jsonl(d / "ids.jsonl", [{"doc_id": x["doc_id"]} for x in docs])
        write_json(d / "manifest.json", {**settings, "n": len(docs)})

    def _corpus(self, d, corpus, settings):
        if not (d / "manifest.json").exists():
            self._save(d, corpus, settings)
        ids = [r["doc_id"] for r in read_jsonl(d / "ids.jsonl")]
        if ids != [x["doc_id"] for x in corpus]:
            raise RuntimeError(f"cached corpus ids in {d} do not match the corpus")
        self.stats["corpus_cache"] = str(d)
        return np.load(d / "embeddings.npy", mmap_mode="r")


def search(q: np.ndarray, d: np.ndarray, top_n: int, batch: int = 256):
    """Exact inner product (cosine on normalised vectors); GPU when available."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    D = torch.from_numpy(np.ascontiguousarray(d)).to(device)
    out = []
    for s in range(0, len(q), batch):
        Q = torch.from_numpy(np.ascontiguousarray(q[s:s + batch])).to(device)
        scores, idx = (Q @ D.T).topk(min(top_n, D.shape[0]), dim=1)
        out += list(zip(scores.cpu().numpy(), idx.cpu().numpy()))
    return out
