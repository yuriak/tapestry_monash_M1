"""Greedy query rewriting with the standalone Llama checkpoint."""
from ..qreason import load_model, task_for
from ..registry import register


def prompt_ids(tok, task, question):
    ids = tok.encode(question, add_special_tokens=False)
    if len(ids) > task.question_tokens:
        half = task.question_tokens // 2
        question = tok.decode(ids[:half]) + "\n...\n" + tok.decode(ids[-half:])
    system = f"Rewrite the request as a standalone retrieval query. {task.rewrite} Output only the search text."
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok.encode(prompt, add_special_tokens=False)


@register("rewrite", "llama_qreason")
class LlamaQReason:
    resource = "generate"

    def run(self, inputs, cfg):
        import torch

        if not inputs:
            return []
        task = task_for(cfg)
        tok, model = load_model(cfg)
        size = cfg.get("batch_size", 2)
        output = []
        for start in range(0, len(inputs), size):
            rows = inputs[start:start + size]
            prompts = [prompt_ids(tok, task, row["question"]) for row in rows]
            batch = tok.pad({"input_ids": prompts}, padding=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                ids = model.generate(**batch, do_sample=False, pad_token_id=tok.pad_token_id,
                                     max_new_tokens=cfg.get("max_new_tokens", task.new_tokens))
            texts = tok.batch_decode(ids[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
            for row, text in zip(rows, texts, strict=True):
                if not text.strip():
                    raise ValueError(f"Empty rewrite for {row['qid']}")
                output.append({"qid": row["qid"], "search_query": text})
        return output
