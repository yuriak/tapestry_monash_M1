"""JSONL/JSON files, hashing and corpus access shared by all stages."""
import hashlib
import json
import os
import uuid
from functools import lru_cache
from pathlib import Path

from .schema import validate


def read_jsonl(path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}, line {line_no}, column {exc.colno}: {exc.msg}") from exc
    return rows


def write_jsonl(path, records) -> None:
    _atomic_write(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj) -> None:
    _atomic_write(path, json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")


def _tmp_for(path: Path) -> Path:
    """A temp name unique to this writer, so two jobs writing the same file never share one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")


def _atomic_write(path, text: str) -> None:
    path = Path(path)
    tmp = _tmp_for(path)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def save_npy(path, array) -> None:
    """np.save, but readers only ever see a complete file (write to a temp file, then rename)."""
    import numpy as np
    path = Path(path)
    tmp = _tmp_for(path)
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def stable_hash(obj, n: int = 12) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:n]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=2)
def load_corpus(path) -> dict[str, dict]:
    """doc_id -> record, in file order. Cached because several components in one process need it."""
    docs = validate(read_jsonl(path), "corpus")
    return {d["doc_id"]: d for d in docs}


def doc_text(doc: dict) -> str:
    """Text used for embedding and reranking: title prepended only when the text lacks it."""
    title, text = doc.get("title") or "", doc["text"]
    return text if title in text else f"{title}\n\n{text}"
