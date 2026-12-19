"""Answer one JSONL question file against one authorized corpus."""
import argparse
import gc
import os
from pathlib import Path

import yaml

from rag.io import load_corpus, read_jsonl, sha256_file, stable_hash, write_jsonl
from rag.models import resolve_model
from rag.registry import get
from rag.schema import validate


ALIASES = {
    "general": "general", "ei": "ei", "evidence_inference": "ei", "sovereign_ei": "ei",
    "contract": "contract", "contractnli": "contract", "sovereign_contract": "contract",
    "bio": "bio", "mini_bioasq": "bio", "bar": "bar", "barexam_qa": "bar",
    "housing": "housing", "housing_qa": "housing", "legal": "legal", "legal_rag_bench": "legal",
}


def task_config(task):
    settings = {"domain": "general" if task == "general" else
                "biomedical" if task in ("ei", "bio") else "legal"}
    if task in ("ei", "contract"):
        settings["filter"] = {"query": "source", "corpus": "parent_id"}
    if task == "ei":
        settings.update(
            instruction="Based on the trial, how does the intervention affect the outcome relative to the comparator?",
            label_map={"increased": "significantly increased", "decreased": "significantly decreased",
                       "no difference": "no significant difference"})
    if task == "contract":
        settings.update(
            instruction="Classify the hypothesis under the agreement. Choose Entailment if it follows, "
                        "Contradiction if it conflicts, and Not Mentioned if neither is established.",
            label_map={"entailment": "Entailment", "contradiction": "Contradiction", "not mentioned": "Not Mentioned"},
            label_order=["entailment", "contradiction", "not mentioned"])
    if task == "housing":
        settings.update(filter="state", instruction="The question is about {state} law. "
                        "Evidence, when given, comes from {state} statutes.")
    return settings


def check_filters(settings, docs, queries):
    rule = settings.get("filter")
    if not rule:
        return
    qf, cf = (rule, rule) if isinstance(rule, str) else (rule["query"], rule["corpus"])
    for records, key, field in ((docs, "doc_id", cf), (queries, "qid", qf)):
        for row in records:
            value = row["meta"].get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{row[key]} requires nonempty meta.{field}")


def stage(kind, name, rows, settings, ctx):
    worker = get(kind, name)()
    try:
        result = worker.run(rows, {**settings, "_ctx": ctx})
        if [item["qid"] for item in result] != [item["qid"] for item in rows]:
            raise RuntimeError(f"Record count or order changed during {kind}")
        return result
    finally:
        del worker
        gc.collect()
        import torch
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()


def rewrite_input(q):
    choices = "\n".join(f"{k}. {v}" for k, v in (q["choices"] or {}).items())
    return {"qid": q["qid"], "question": q["question"] + "\n" + choices}


def run(args):
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if cfg["profile"] not in {"native", "tapestry"}:
        raise ValueError("Select native or tapestry")
    tapestry = cfg["profile"] == "tapestry"
    if args.output.resolve() in {p.resolve() for p in (args.config, args.corpus, args.queries)}:
        raise ValueError("Choose an output separate from the inputs")
    scope = cfg.get("authorization_scope")
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError("Configure authorization_scope")
    task = ALIASES[args.task]
    dataset = task_config(task)
    load_corpus.cache_clear()
    signature = sha256_file(args.corpus)
    docs = load_corpus(args.corpus)
    if signature != sha256_file(args.corpus):
        raise ValueError("Corpus changed while it was being read")
    queries = validate(read_jsonl(args.queries), "queries")
    check_filters(dataset, docs.values(), queries)
    models = cfg["models"]
    if models["embedding"].get("top_n") != 100:
        raise ValueError("Expected retrieval depth 100")
    cache = Path(cfg["cache"]).expanduser()
    namespace = stable_hash([scope, signature, dataset.get("filter"), models["embedding"]], 64)
    ctx = dict(corpus=args.corpus, data_sig={"corpus": signature}, dataset_cfg=dataset,
               dataset=namespace, cache=cache, seed=20261213)
    generator = models["generator"].copy()
    if tapestry:
        from fedmoe.assemble import DEFAULT_SITE, assemble

        task_name = {"ei": "evidence_inference", "bio": "mini_bioasq"}.get(task, "general")
        rewrite = dict(models["llama_qreason"], task=task_name)
        rank = dict(models["qreason_rerank"], task=task_name)
        for settings in (rewrite, rank):
            settings["model"], settings["revision"] = resolve_model(settings)
        path = assemble(generator, cfg["components"], cfg.get("deployment", DEFAULT_SITE), cache=cache)
        generator.update(model=str(path), revision=None)
        search = stage("rewrite", "llama_qreason", [rewrite_input(q) for q in queries], rewrite, ctx)
    else:
        generator["model"], generator["revision"] = resolve_model(generator)
        rewrite, rank = {}, models["reranker"]
        search = stage("rewrite", "identity", queries, rewrite, ctx)
    ctx["rewrite_cfg"] = rewrite
    inputs = [{**item, "meta": q["meta"]} for q, item in zip(queries, search, strict=True)]
    candidates = stage("retrieve", "dense", inputs, models["embedding"], ctx)
    if tapestry:
        for item in candidates:
            item["hits"].sort(key=lambda h: (-h["score"], h["doc_id"]))
            for i, hit in enumerate(item["hits"], 1):
                hit["rank"] = i
    rank_rows = [{**s, **c} for s, c in zip(search, candidates, strict=True)]
    ranked = stage("rerank", "qreason_rerank" if tapestry else "qwen3", rank_rows, rank, ctx)
    questions = [{**q, "hits": r["hits"]} for q, r in zip(queries, ranked, strict=True)]
    prompts = stage("context", "stuff", questions, generator, ctx)
    answers = stage("generate", "vllm", prompts, generator, ctx)
    calls = [dict(qid=q["qid"], qtype=q["qtype"], calls=[a]) for q, a in zip(queries, answers, strict=True)]
    predictions = stage("aggregate", "passthrough", calls, {}, ctx)
    write_jsonl(args.output, predictions)


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "corpus", "queries", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--task", choices=sorted(ALIASES), default="general",
                        type=lambda value: value.lower().replace("-", "_"))
    run(parser.parse_args())
