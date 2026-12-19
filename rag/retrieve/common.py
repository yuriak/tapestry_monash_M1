"""Metadata-filter partitioning shared by the dense retriever stages."""
from collections import defaultdict


def partition(queries: list[dict], docs: list[dict], dataset_cfg: dict):
    """Yield (filter value, query indices, doc indices). Without a filter: one group with everything.

    Dataset config `filter: state` uses meta.state on both sides; `filter: {query: pmcid, corpus: parent_id}`
    names the field on each side.
    """
    f = dataset_cfg.get("filter")
    if not f:
        yield None, list(range(len(queries))), list(range(len(docs)))
        return
    qf, cf = (f, f) if isinstance(f, str) else (f["query"], f["corpus"])
    by_doc, by_query = defaultdict(list), defaultdict(list)
    for i, d in enumerate(docs):
        by_doc[str(d["meta"].get(cf))].append(i)
    for i, q in enumerate(queries):
        if qf not in q["meta"]:
            raise KeyError(f"query {q['qid']} has no meta.{qf} for the retrieval filter")
        by_query[str(q["meta"][qf])].append(i)
    for value, qi in by_query.items():
        yield value, qi, by_doc.get(value, [])


def hits(doc_ids: list[str], scores, indices) -> list[dict]:
    return [{"doc_id": doc_ids[j], "score": float(s), "rank": r + 1} for r, (s, j) in enumerate(zip(scores, indices))]
