"""Validate unlabelled inputs before loading any weights."""
QTYPES = {"free", "yesno", "mc", "label3"}


def validate(records, kind):
    if not records:
        raise ValueError(f"Empty {kind} file")
    doc = kind == "corpus"
    key, field = ("doc_id", "text") if doc else ("qid", "question")
    seen = set()
    for i, row in enumerate(records, 1):
        where = f"{kind} record {i}"
        if not isinstance(row, dict):
            raise ValueError(f"{where} must be an object")
        for k in (key, field):
            if not isinstance(row.get(k), str) or not row[k].strip():
                raise ValueError(f"{where} needs a nonempty {k}")
        if row[key] in seen:
            raise ValueError(f"{where} has duplicate {key} {row[key]!r}")
        seen.add(row[key])
        if not isinstance(row.setdefault("meta", {}), dict):
            raise ValueError(f"{where} needs object metadata")
        if doc:
            if not isinstance(row.get("title", ""), str):
                raise ValueError(f"{where} has an invalid title")
            continue
        choices = row.setdefault("choices", None)
        if choices is not None and (not isinstance(choices, dict) or
                any(not k.strip() or not isinstance(v, str) or not v.strip() for k, v in choices.items())):
            raise ValueError(f"{where} choices must map labels to nonempty strings")
        qtype = row.setdefault("qtype", row.get("question_type", "free"))
        if not isinstance(qtype, str) or qtype not in QTYPES or row.get("question_type", qtype) != qtype:
            raise ValueError(f"{where} has an invalid or conflicting question type")
        if qtype == "mc" and (not choices or set(choices) != set("ABCD")):
            raise ValueError(f"{where} needs choices A, B, C and D")
    return records
