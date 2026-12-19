"""Shared task settings and model loading for the two QReason stages."""
from dataclasses import dataclass
from pathlib import Path

import yaml

from .models import resolve_model


@dataclass(frozen=True)
class Task:
    rewrite: str
    rank: str
    document_tokens: int
    query_tokens: int = 448
    question_tokens: int = 640
    new_tokens: int = 320


_LEGAL = "Retrieve a legal passage that answers the query, respecting its legal issues and jurisdiction."
_REQUEST = ("Find legal authority. Preserve the exact request and specific facts. "
            "Expand the legal issue into a question that the passage should address.")
TASKS = {
    "general": Task(
        "Preserve the question, key terms and constraints. Do not answer the question.",
        "Given a web search query, retrieve relevant passages that answer the query", 2048),
    "mini_bioasq": Task(
        "Preserve the exact biomedical question and all scientific names as a concise search request. "
        "Do not predict the answer or invent a study.",
        "Given a biomedical question, retrieve relevant biomedical abstracts that answer the question.", 640),
    "evidence_inference": Task(
        "Find the reported trial result. Put the outcome first, preserving the intervention, comparator, "
        "numerical details and time frame.",
        "Identify a sentence providing evidence about the effect of the intervention compared with the "
        "comparator on the specified outcome.", 360),
    "casehold": Task(
        "Predict the missing holding, then reproduce the full citation context verbatim, preserving <HOLDING>.",
        "Given a legal case citation context, identify the holding that best fits the context",
        384, query_tokens=556, new_tokens=490),
    "il_pcsr_statutes": Task(
        "Identify the Indian statutory provisions at issue. State the issue, predict provision titles and "
        "quote distinct passages about the applicable sections and their requirements verbatim.",
        "Retrieve the statutory provision relevant to the legal issues in this masked Indian court judgment.",
        512, query_tokens=656, question_tokens=8192, new_tokens=550),
    "il_pcsr_precedents": Task(
        "Identify the issue. Quote multiple distinct excerpts from earlier judgments verbatim. Include the "
        "legal tests, key facts and exact wording around citations.",
        "Retrieve a precedent relevant to the legal reasoning in this masked Indian court judgment.",
        6144, query_tokens=880, question_tokens=8192, new_tokens=740),
    "judicialmind": Task(_REQUEST, _LEGAL, 768),
    "au_tax": Task(_REQUEST, _LEGAL, 15000, query_tokens=640),
}


def task_for(cfg):
    dataset = cfg.get("_ctx", {}).get("dataset")
    return TASKS[cfg["task"]] if "task" in cfg else TASKS.get(dataset, TASKS["general"])


def model_config(name):
    path = Path(__file__).resolve().parents[1] / "configs" / "tapestry.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))["models"][name]
    cfg["model"], cfg["revision"] = resolve_model(cfg)
    return cfg


def load_model(cfg):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, revision = cfg["model"], cfg.get("revision")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, cfg.get("dtype", "bfloat16")) if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left",
                                        clean_up_tokenization_spaces=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype)
    if cfg.get("adapter"):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, cfg["adapter"])
    return tok, model.to(device).eval()
