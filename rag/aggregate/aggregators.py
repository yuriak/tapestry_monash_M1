"""generations -> predictions. Each input row is a query with `calls` (prompt + generation, in rank order)."""

from ..answer import parse_answer, parse_citations
from ..registry import register


def _labels(cfg):
    return cfg["_ctx"]["dataset_cfg"].get("label_map")


def _prediction(q, answer, call):
    _, ids = parse_citations(call["text"], call["doc_labels"], call["doc_ids"])
    return {"qid": q["qid"], "answer": answer, "citations": list(dict.fromkeys(ids))}


@register("aggregate", "passthrough")
class Passthrough:
    """stuff: one call per question, parsed directly."""

    def run(self, inputs, cfg):
        out = []
        for q in inputs:
            if len(q["calls"]) != 1:
                raise ValueError(f"passthrough expects one call per question, {q['qid']} has {len(q['calls'])}")
            c = q["calls"][0]
            out.append(_prediction(q, parse_answer(c["text"], q["qtype"], _labels(cfg)), c))
        return out
