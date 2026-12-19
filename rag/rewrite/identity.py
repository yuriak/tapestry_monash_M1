from ..registry import register


@register("rewrite", "identity")
class Identity:
    """Default: the retrieval query is the question itself."""

    def run(self, inputs, cfg):
        return [{"qid": q["qid"], "search_query": q["question"]} for q in inputs]
