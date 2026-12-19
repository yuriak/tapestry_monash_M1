"""Answer format and citation parsing, shared by context and aggregation so they never import each other.
A parse failure returns None and remains visible in the output."""
import re

ANSWER_LINE = re.compile(r"\bANSWER\b\s*\**\s*:\s*(.*)$", re.M | re.I)  # last match wins, even mid-line
BRACKET = re.compile(r"\[([^\[\]\n]{1,40})\]")
LABEL = re.compile(r"D\d+")
DEFAULT_LABELS = {"increased": "significantly increased", "decreased": "significantly decreased",
                  "no difference": "no significant difference"}


# The line the prompt asks for, per question type. label3 uses the dataset's own labels ({increased} etc.) so the model
# keeps the statistical-significance criterion; the parser also accepts the short keys.
FORMAT = {"yesno": "Yes or No", "mc": "A, B, C or D", "label3": "{increased}, {decreased} or {no difference}",
          "free": "<your answer in one or two sentences>"}  # <...> so small models don't copy it literally
EMPTY = "<empty>"  # evidence placeholder when retrieval ran but returned nothing (e.g. empty filter group)


def strip_think(text: str) -> str:
    """Keep what follows the last </think> (the template may put the opening <think> in the prompt);
    an unclosed <think> is cut reasoning, so drop it."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.split("<think>", 1)[0].strip()


def parse_answer(text: str, qtype: str, label_map: dict | None = None, allow_insufficient: bool = False) -> str | None:
    text = strip_think(text)
    if qtype == "free":  # everything after the last ANSWER:
        i = text.upper().rfind("ANSWER:")
        answer = text[i + len("ANSWER:"):].strip() if i >= 0 else ""
        if allow_insufficient and answer.lower().strip(" .*") == "insufficient":
            return "insufficient"
        return answer or None
    lines = ANSWER_LINE.findall(text)
    if not lines:
        return None
    raw = lines[-1].strip().strip("*.`'\" ").lower()
    if allow_insufficient and raw.startswith("insufficient"):
        return "insufficient"
    if qtype == "yesno":
        word = re.match(r"(yes|no)\b", raw)
        return word.group(1).capitalize() if word else None
    if qtype == "mc":
        letter = re.match(r"\(?([abcd])\)?(?![a-z])", raw)
        return letter.group(1).upper() if letter else None
    if qtype == "label3":
        # Exact match only: the short word the prompt asks for, or the full dataset label.
        # Anything else (e.g. "no significant increase") is unparseable, never a guessed label.
        labels = label_map or DEFAULT_LABELS
        allowed = {**labels, **{v.lower(): v for v in labels.values()}}
        return allowed.get(" ".join(raw.split()))
    raise ValueError(f"cannot parse an answer for qtype {qtype!r}")


def parse_citations(text: str, labels: list[str], doc_ids: list[str]) -> tuple[int, list[str]]:
    """(number of citation-like brackets, doc ids of the well-formed ones that point to provided evidence).
    Only `[D3]` is well formed; `[D1, D2]` counts as one malformed citation."""
    by_label = dict(zip(labels, doc_ids))
    found = [b.strip() for b in BRACKET.findall(strip_think(text)) if LABEL.search(b)]
    return len(found), [by_label[b] for b in found if b in by_label]
