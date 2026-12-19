"""Qwen relevance scores from a single rewritten query and each candidate."""
from ..io import doc_text, load_corpus
from ..qreason import load_model, task_for
from ..registry import register
from .qwen3 import PREFIX, SUFFIX


def encode_pairs(tok, task, query, documents):
    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    # Encode each segment independently so the prompt boundaries stay fixed.
    ids = encode(query)
    limit = task.query_tokens
    if len(ids) > limit:
        ids = ids[:(limit + 1) // 2] + ids[-(limit // 2):]
    start = encode(PREFIX + f"<Instruct>: {task.rank}\n<Query>: ") + ids + encode("\n<Document>: ")
    end = encode(SUFFIX)
    limit = task.document_tokens
    pairs = []
    for text in documents:
        if len(text) > 10 * limit:
            text = text[:7 * limit] + " ... " + text[-3 * limit:]
        doc = encode(text)
        if len(doc) > limit:
            tail = limit // 4
            doc = doc[:limit - tail] + doc[-tail:]
        pairs.append(start + doc + end)
    return pairs


def scores(tok, model, task, query, documents, batch_size):
    """Differentiable yes-minus-no logits, also used by the standalone training examples."""
    import torch

    pairs = encode_pairs(tok, task, query, documents)
    yes, no = tok.convert_tokens_to_ids(["yes", "no"])
    values = []
    for i in range(0, len(pairs), batch_size):
        batch = tok.pad({"input_ids": pairs[i:i + batch_size]}, padding=True, return_tensors="pt")
        logits = model(**batch.to(model.device), use_cache=False, logits_to_keep=1).logits[:, -1].float()
        values.append(logits[:, yes] - logits[:, no])
    return torch.cat(values)


def ranked_hits(candidates, values):
    ordered = sorted(zip(candidates, values, strict=True), key=lambda item: -item[1])
    hits = []
    for rank, (doc, score) in enumerate(ordered, 1):
        hit = {"doc_id": doc["doc_id"], "rank": rank, "score": score}
        if "rank" in doc and "score" in doc:
            hit.update(retrieval_rank=doc["rank"], retrieval_score=doc["score"])
        hits.append(hit)
    return hits


@register("rerank", "qreason_rerank")
class QReasonReranker:
    resource = "rerank"

    def run(self, inputs, cfg):
        import torch

        corpus = load_corpus(cfg["_ctx"]["corpus"]) if "_ctx" in cfg else None
        task = task_for(cfg)
        output = []
        model = None
        for row in inputs:
            candidates = row["hits"]
            values = []
            if candidates:
                if model is None:
                    tok, model = load_model(cfg)
                texts = [doc_text(corpus[c["doc_id"]] if corpus is not None else c) for c in candidates]
                with torch.inference_mode():
                    values = scores(tok, model, task, row["search_query"], texts, cfg.get("batch_size", 4)).tolist()
            output.append({"qid": row["qid"], "hits": ranked_hits(candidates, values)})
        return output
