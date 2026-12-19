"""Two-site Granite training on the four prepared views of each fact."""
import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer


def chunks(items, n=8):
    for i in range(0, len(items), n):
        yield items[i:i + n]

@torch.no_grad()
def adam_step(params, state, step, lr, pack_size=8):
    # Track rounding residuals and compute Adam updates in FP32.
    active = [p for p in params if p.grad is not None]
    norm = float(torch.nn.utils.clip_grad_norm_(active, 1.0, error_if_nonfinite=True))
    assert active and norm > 0
    for pack in chunks(active, pack_size):
        for p in pack:
            if p not in state:
                state[p] = [torch.zeros_like(p) for _ in range(3)]

        def flat(tensors):
            return torch.cat([t.view(-1) for t in tensors]).float()
        grad = flat([p.grad for p in pack])
        m, v, err = [flat([state[p][i] for p in pack]) for i in range(3)]
        m.lerp_(grad, 0.1)
        v.mul_(0.999).addcmul_(grad, grad, value=0.001)
        w = flat(pack).add_(err)
        w.addcdiv_(m, (v / (1 - 0.999 ** step)).sqrt_().add_(1e-08), value=-lr / (1 - 0.9 ** step))
        rounded = w.bfloat16()
        err = w.sub_(rounded)
        for j, p in enumerate(pack):
            sl = slice(j * p.numel(), (j + 1) * p.numel())
            p.copy_(rounded[sl].view_as(p))
            for dest, src in zip(state[p], (m, v, err)):
                dest.copy_(src[sl].view_as(p))
            p.grad = None
    return norm

def experts(model):
    c = model.config
    assert (c.model_type, c.num_hidden_layers, c.num_local_experts, c.num_experts_per_tok, c.max_position_embeddings) == ('granitemoe', 32, 40, 8, 131072)
    model.requires_grad_(False)
    params = []
    for layer in model.model.layers:
        block = layer.block_sparse_moe
        for part in (block.input_linear, block.output_linear):
            assert part.weight.shape[0] == 40 and part.weight.ndim == 3
            params.append(part.weight.requires_grad_(True))
    assert len(params) == 64
    return params

@torch.no_grad()
def step(params, views, state, count, idx):
    for v, p in zip(views, params, strict=True):
        v.grad = p.grad[idx]
        p.grad = None
    return adam_step(views, state, count, 1e-05, pack_size=1)

@torch.no_grad()
def merge(active, state, start, count):
    """Reduce only weighted eligible deltas. Keep local Adam moments."""
    assert count > 0
    total = torch.tensor(count, device=active[0].device)
    dist.all_reduce(total)
    weight = count / int(total)
    for i, (p, base) in enumerate(zip(active, start, strict=True)):
        delta = (p.float() + state[p][2] - base) * weight
        assert delta.shape == p.shape
        dist.all_reduce(delta)
        base.add_(delta)
        p.copy_(base)
        state[p][2].copy_(base - p.float())

def backward(model, batch, limit):
    size = max(1, limit // max((len(v[0]) for v in batch)))
    loss_sum = 0.0
    for block in chunks(batch, size):
        width = max((len(v[0]) for v in block))
        ids = torch.tensor([x + [0] * (width - len(x)) for x, *_ in block], device='cuda')
        hidden = model.model(ids, use_cache=False).last_hidden_state
        losses = []
        for i, (x, c, *_) in enumerate(block):
            assert 0 < c < len(x) - 1 and x[-1] == model.config.eos_token_id and (0 not in x[c:-1])
            logits = model.lm_head(hidden[i, c - 1:len(x) - 1]) / model.config.logits_scaling
            losses.append(torch.nn.functional.cross_entropy(logits.float(), ids[i, c:len(x)]))
        loss = sum(losses) / len(batch)
        loss.backward()
        loss_sum += float(loss.detach())
        del hidden, logits, losses, loss
    return loss_sum


BASE = "ibm-granite/granite-3.1-3b-a800m-instruct"
REVISION = "a02780686e08a03fe0d2679a293b5c74a90efa89"
SEED = 20261213
SLICES = {"shared": slice(0, 28), "private": slice(28, 40)}


def presentations(folder, site, tokenizer):
    """The export stores four consecutive views for each fact in stable order."""
    views = {}
    for policy in SLICES:
        path = folder / (policy + ".jsonl")
        records = [json.loads(line)["messages"] for line in path.read_text().splitlines()]
        count = {"A": (276, 275), "B": (275, 272)}[site][int(policy == "private")]
        if len(records) != count * 4:
            raise ValueError(f"Expected {count} four-view groups in {path}")
        views[policy] = []
        for messages in records:
            if [m["role"] for m in messages] != ["system", "user", "assistant"]:
                raise ValueError("Expected a system instruction, question and answer")
            ids = tokenizer.apply_chat_template(messages[:2], add_generation_prompt=True,
                                                documents=[], tokenize=True, return_dict=False)
            target = tokenizer.encode(messages[2]["content"], add_special_tokens=False)
            views[policy].append((ids + target + [tokenizer.eos_token_id], len(ids)))

    ticks = []
    for exposure in range(8):
        blocks = {}
        for policy, group in views.items():
            order = list(range(len(group) // 4))
            random.Random(f"{SEED}/F/{site}/{policy}/{exposure}").shuffle(order)
            samples = [group[4*i + exposure % 4] for i in order]
            blocks[policy] = [(policy, batch) for batch in chunks(samples)]
        shared, private = blocks["shared"], blocks["private"]
        for j, batch in enumerate(shared):
            lo = j * len(private) // len(shared)
            hi = (j+1) * len(private) // len(shared)
            ticks.append([batch, *private[lo:hi]])
    for r in range(10):
        yield [batch for tick in ticks[r*len(ticks)//10:(r+1)*len(ticks)//10] for batch in tick]


def train(args):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    if dist.get_world_size() != 2:
        raise ValueError("Launch exactly two workers")
    site = "AB"[dist.get_rank()]
    name = "site_" + site.lower()
    target = args.output / name
    target.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, revision=REVISION, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    params = experts(model)
    model.train()
    groups = {k: [p.detach()[sl] for p in params] for k, sl in SLICES.items()}
    states = {k: {} for k in groups}
    counters = Counter()
    origin = [p.float() for p in groups["shared"]]
    for r, batches in enumerate(presentations(args.data / name, site, tok), 1):
        count = 0
        for policy, batch in batches:
            backward(model, batch, 8192)
            counters[policy] += 1
            step(params, groups[policy], states[policy], counters[policy], SLICES[policy])
            if policy == "shared":
                count += len(batch)
        merge(groups["shared"], states["shared"], origin, count)
        print(name, "completed round", r, flush=True)
    model.save_pretrained(target, max_shard_size="10GB", safe_serialization=True)
    tok.save_pretrained(target)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    train(parser.parse_args())
