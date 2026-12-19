"""Numbered evidence for single-answer generation."""
from ..answer import DEFAULT_LABELS, EMPTY, FORMAT
from ..io import load_corpus
from ..registry import register


def messages(q: dict, docs: list[tuple[str, dict]] | None, cfg: dict) -> list[dict]:
    """Render ordered (label, corpus record) pairs."""
    domain = cfg["_ctx"]["dataset_cfg"].get("domain", "general")
    system = [f"You answer questions in the {domain} domain."]
    if instruction := cfg["_ctx"]["dataset_cfg"].get("instruction"):  # per-question context, e.g. housing_qa's state
        system.append(instruction.format_map(q["meta"]))
    user = []
    if docs is not None:
        cite = cfg.get("cite", True) and bool(docs)  # nothing to cite when the evidence is <empty>
        system.append("Use the evidence below." + (f" Cite the evidence you rely on as {', '.join(f'[{l}]' for l, _ in docs[:2])}." if cite else ""))
        if cite:  # free answers too: otherwise models put "[D1] [D3]" on the ANSWER line as the answer
            system.append("Put the citations before the ANSWER line.")
        system.append("If the evidence is insufficient, answer with your best judgement.")
        blocks = [f"[{label}] {d.get('title') or ''}".rstrip() + "\n" + d["text"] for label, d in docs]
        user.append("Evidence:\n" + ("\n\n".join(blocks) or EMPTY))
    labels = cfg["_ctx"]["dataset_cfg"].get("label_map") or DEFAULT_LABELS
    if q["qtype"] == "label3" and (order := cfg["_ctx"]["dataset_cfg"].get("label_order")):
        if len(order) != 3 or set(order) != set(labels):
            raise ValueError("Expected three ordered labels")
        fmt = f"{labels[order[0]]}, {labels[order[1]]} or {labels[order[2]]}"
    else:
        fmt = FORMAT[q["qtype"]].format_map(labels) if q["qtype"] == "label3" else FORMAT[q["qtype"]]
    system.append(f"End with one line: ANSWER: {fmt}")
    choices = "".join(f"\n{k}. {v}" for k, v in (q["choices"] or {}).items())
    user.append(f"Question: {q['question']}{choices}")
    return [{"role": "system", "content": "\n".join(system)}, {"role": "user", "content": "\n\n".join(user)}]


@register("context", "stuff")
class Stuff:
    """Trim only the lowest-ranked whole passages, then retain the exact token IDs."""

    def run(self, inputs, cfg):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg.get("revision"))
        corpus = load_corpus(cfg["_ctx"]["corpus"])
        output = []
        for q in inputs:
            ids = [hit["doc_id"] for hit in q["hits"][:10]]
            while True:
                labels = [f"D{i+1}" for i in range(len(ids))]
                docs = [(label, corpus[key]) for label, key in zip(labels, ids, strict=True)]
                text = tok.apply_chat_template(messages(q, docs, cfg), tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
                tokens = tok.encode(text, add_special_tokens=False)
                if len(tokens) <= 31744:
                    break
                if not ids:
                    raise ValueError(f"Question {q['qid']} exceeds the prompt budget")
                ids.pop()
            output.append(dict(qid=q["qid"], doc_labels=labels, doc_ids=ids, prompt_token_ids=tokens))
        return output
