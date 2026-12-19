"""Two independent LoRA examples. Each invocation updates just one model."""
import argparse
from pathlib import Path

from rag.io import read_jsonl
from rag.qreason import TASKS, load_model, model_config
from rag.rerank.qreason import scores
from rag.rewrite.llama_qreason import prompt_ids


def reward(values):
    """One relevant document at index zero. Combine rank and soft pairwise accuracy."""
    gap = values[0] - values[1:]
    reciprocal_rank = 1.0 / (1 + (gap <= 0).sum())
    return (reciprocal_rank + gap.sigmoid().mean()) / 2


def reranker_loss(ranker, task, row):
    docs = [row["positive"], *row["negatives"]]
    logits = scores(*ranker, task, row["search_query"], docs, batch_size=4)
    return -logits.log_softmax(dim=0)[0]


def rewriter_loss(writer, ranker, task, row, samples, max_tokens):
    """Group-relative REINFORCE with a frozen relevance model."""
    import torch
    import torch.nn.functional as F

    tok, model = writer
    docs = [row["positive"], *row["negatives"]]
    prompt = torch.tensor([prompt_ids(tok, task, row["question"])], device=model.device)
    with torch.no_grad():
        ids = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                             do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                             pad_token_id=tok.pad_token_id, num_return_sequences=samples,
                             max_new_tokens=max_tokens)
        generated = ids[:, prompt.size(1):]
        texts = tok.batch_decode(generated, skip_special_tokens=True)
        rewards = torch.stack([
            reward(scores(*ranker, task, text.strip(), docs, batch_size=4))
            if text.strip() else torch.zeros((), device=model.device) for text in texts
        ])
        advantages = (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(1e-5)
        # Include the first stop token in the loss, even when it doubles as padding.
        stops = torch.as_tensor(model.generation_config.eos_token_id, device=model.device)
        ended = torch.isin(generated, stops).long()
        mask = ended.cumsum(1) - ended == 0

    # Only the generated suffix contributes. The last prompt position predicts its first token.
    logits = model(input_ids=ids[:, :-1], use_cache=False,
                   logits_to_keep=generated.size(1)).logits.float()
    nll = F.cross_entropy(logits.transpose(1, 2), generated, reduction="none")
    return (advantages * (nll * mask).sum(dim=1)).mean()


def train(args):
    import torch
    from peft import LoraConfig, get_peft_model

    rows = read_jsonl(args.data)
    rewrite = args.mode == "rewrite"
    field = "question" if rewrite else "search_query"
    if not rows or any(not r.get(field) or not r.get("positive") or
                       not isinstance(r.get("negatives"), list) or not r["negatives"] for r in rows):
        raise ValueError(f"Expected {field}, positive and a nonempty negatives list on every row")
    torch.manual_seed(args.seed)
    task = TASKS[args.task]
    rank_cfg = model_config("qreason_rerank")
    rank_cfg.pop("adapter", None)
    ranker = load_model(rank_cfg)
    if rewrite:
        ranker[1].requires_grad_(False).eval()
        writer_cfg = model_config("llama_qreason")
        writer_cfg.pop("adapter", None)
        tokenizer, base = load_model(writer_cfg)
    else:
        tokenizer, base = ranker

    config = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
    model = get_peft_model(base, config)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    for epoch in range(args.epochs):
        for i in torch.randperm(len(rows)).tolist():
            optimizer.zero_grad(set_to_none=True)
            if rewrite:
                loss = rewriter_loss((tokenizer, model), ranker, task, rows[i], args.samples, args.max_tokens)
            else:
                loss = reranker_loss((tokenizer, model), task, rows[i])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            print(f"epoch={epoch+1} row={i} loss={loss.item():.4f} grad_norm={norm.item():.4f}")
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["rewrite", "rerank"])
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", choices=sorted(TASKS), default="general")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=4, help="rewrites per question")
    parser.add_argument("--max-tokens", type=int, default=96, help="tokens per sampled rewrite")
    args = parser.parse_args()
    if args.samples < 2 or args.max_tokens < 1 or args.epochs < 1 or args.lr <= 0:
        parser.error("use at least two samples and positive token, epoch and learning rate values")
    train(args)
