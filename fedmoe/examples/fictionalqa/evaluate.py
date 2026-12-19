"""Evaluate both endpoints under the closed-book sharing simulation."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata

SYSTEM = "Answer the question about a fictional world. Give only the short answer, with no explanation."
SITES = ("site_a", "site_b")


def normalize(text):
    chars = unicodedata.normalize("NFKC", text or "").lower()
    return " ".join("".join(" " if unicodedata.category(c).startswith("P") else c for c in chars).split())


def endpoint(rows, site, model):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model)
    prompts = []
    for row in rows:
        chat = [dict(role="system", content=SYSTEM), dict(role="user", content=row["question"])]
        tokens = tok.apply_chat_template(chat, documents=[], add_generation_prompt=True,
                                         tokenize=True, return_dict=False)
        prompts.append({"prompt_token_ids": tokens})
    engine = LLM(model=str(model), dtype="bfloat16", max_model_len=12288, seed=20261213,
                 enforce_eager=True, max_num_seqs=96, max_num_batched_tokens=16384,
                 generation_config="vllm", gpu_memory_utilization=0.86)
    params = SamplingParams(temperature=0, top_p=1, top_k=-1, max_tokens=64, seed=20261213)
    total, correct = Counter(), Counter()
    for row, result in zip(rows, engine.generate(prompts, params), strict=True):
        key = ("owner_" if row["owner"] == site else "peer_") + row["visibility"]
        prediction = normalize(result.outputs[0].text)
        total[key] += 1
        correct[key] += int(bool(prediction) and prediction == normalize(row["reference_answer"]))
    return dict(total=total, correct=correct)


def main(args):
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines()]
    if len(rows) != 195 or len({r["id"] for r in rows}) != 195 or any(r["owner"] not in SITES for r in rows):
        raise ValueError("Expected 195 distinct evaluation questions with valid owners")
    if Counter(r["visibility"] for r in rows) != {"shared": 104, "private": 91}:
        raise ValueError("Incorrect visibility counts")
    if args.endpoint:
        stats = endpoint(rows, args.endpoint, args.models / args.endpoint)
        args.counts.write_text(json.dumps(stats))
        return
    # Each engine exits before the other loads. Only aggregate counts leave a worker.
    total, correct = Counter(), Counter()
    with tempfile.TemporaryDirectory() as work:
        for site in SITES:
            path = Path(work) / (site + ".json")
            subprocess.run([sys.executable, __file__, "--data", args.data, "--models", args.models,
                            "--endpoint", site, "--counts", path], check=True)
            result = json.loads(path.read_text())
            total.update(result["total"])
            correct.update(result["correct"])
    expected = {role + "_" + p: n for role in ("owner", "peer") for p, n in (("shared", 104), ("private", 91))}
    if total != expected:
        raise RuntimeError("Incomplete endpoint evaluation")
    for key, n in expected.items():
        print(f"{key}  {correct[key]}/{n}  {correct[key]/n:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--endpoint", choices=SITES, help=argparse.SUPPRESS)
    parser.add_argument("--counts", type=Path, help=argparse.SUPPRESS)
    main(parser.parse_args())
