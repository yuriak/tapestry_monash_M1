"""Qwen3-Reranker, following the model card's Transformers reference implementation.

Outputs the full reordered list (all retrieved hits) with the rerank probability as `score`;
the context builder takes the top k. The original retrieval score and rank are kept.
"""
from ..io import doc_text, load_corpus
from ..models import resolve_model
from ..registry import register

PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
          "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"


@register("rerank", "qwen3")
class Qwen3Reranker:
    resource = "rerank"

    def run(self, inputs, cfg):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        name, rev = resolve_model({"model": "Qwen/Qwen3-Reranker-0.6B", **cfg})
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(name, revision=rev, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=getattr(torch, cfg.get("dtype", "bfloat16"))).to(device).eval()
        prefix, suffix = tok.encode(PREFIX, add_special_tokens=False), tok.encode(SUFFIX, add_special_tokens=False)
        yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
        # unset = the model's context length (the tokenizer's model_max_length can exceed it)
        max_len, bs = cfg.get("max_length") or model.config.max_position_embeddings, cfg.get("batch_size", 8)
        instruction = cfg.get("instruction", DEFAULT_INSTRUCTION)
        corpus = load_corpus(cfg["_ctx"]["corpus"])

        out = []
        for q in inputs:
            pairs = [f"<Instruct>: {instruction}\n<Query>: {q['search_query']}\n<Document>: {doc_text(corpus[h['doc_id']])}"
                     for h in q["hits"]]
            scores = []
            for s in range(0, len(pairs), bs):
                enc = tok(pairs[s:s + bs], padding=False, truncation="longest_first", return_attention_mask=False,
                          max_length=max_len - len(prefix) - len(suffix))
                enc["input_ids"] = [prefix + ids + suffix for ids in enc["input_ids"]]
                batch = tok.pad(enc, padding=True, return_tensors="pt").to(device)
                with torch.no_grad():
                    logits = model(**batch, logits_to_keep=1).logits[:, -1, :]
                pair = torch.stack([logits[:, no], logits[:, yes]], dim=1).float()
                scores += torch.log_softmax(pair, dim=1)[:, 1].exp().tolist()
            order = sorted(range(len(scores)), key=lambda i: -scores[i])  # stable: ties keep retrieval order
            out.append({"qid": q["qid"], "hits": [
                {"doc_id": q["hits"][i]["doc_id"], "score": scores[i], "rank": r + 1,
                 "retrieval_score": q["hits"][i]["score"], "retrieval_rank": q["hits"][i]["rank"]}
                for r, i in enumerate(order)]})
        return out
