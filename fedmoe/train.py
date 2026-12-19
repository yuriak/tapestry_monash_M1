"""Train two sites with four local optimizer shards per site."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import random

from safetensors.torch import save_file
import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from .assemble import BASE, DEPLOYMENTS, base_path, descriptor, fingerprint, require, sha
from .model import Optim, hash_tensors, load


def encode(tokenizer, messages):
    """Label assistant content and EOS only, retaining all earlier context."""
    require(isinstance(messages, list) and messages, "Expected messages")
    tokens, positions, targets = [], [], []
    start = int(messages[0]["role"] == "system")
    for i, message in enumerate(messages):
        text = message["content"]
        require(isinstance(text, str) and text.strip(), "Empty chat message")
        if i < start:
            continue
        expected = "user" if (i-start) % 2 == 0 else "assistant"
        require(message["role"] == expected, "Alternate user and assistant messages")
        if expected == "assistant":
            prompt = tokenizer.apply_chat_template(messages[:i], tokenize=False,
                                                    add_generation_prompt=True, enable_thinking=False)
            prefix = tokenizer.encode(prompt, add_special_tokens=False)
            require(prefix and prefix[:len(tokens)] == tokens, "Inconsistent chat template")
            answer = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
            tokens = prefix + answer
            positions.extend(range(len(prefix)-1, len(tokens)-1))
            targets.extend(answer)
    require(messages[-1]["role"] == "assistant" and targets, "End each example with an assistant answer")
    require(len(tokens) <= 32768, "Example exceeds 32,768 tokens")
    return tokens, positions, targets


def batches(root, tokenizer):
    rng = random.Random(20261213)
    schedule = [[] for _ in range(10)]
    for policy in ("shared", "private"):
        examples = []
        with (root / (policy + ".jsonl")).open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    examples.append(encode(tokenizer, json.loads(line)["messages"]))
        require(len(examples) >= 10, f"Provide at least ten {policy} examples per site")
        rng.shuffle(examples)
        for r in range(10):
            rows = examples[len(examples)*r//10:len(examples)*(r+1)//10]
            rows.sort(key=lambda row: len(row[0]))
            groups = [rows[i:i+8] for i in range(0, len(rows), 8)]
            random.Random(20261213 + r).shuffle(groups)
            for i, group in enumerate(groups):
                schedule[r].append(((i + 0.5) / len(groups), policy, group))
    return [sorted(block, key=lambda x: x[:2]) for block in schedule]


@torch.no_grad()
def synchronize(opt, origin, count, leaders, first):
    """The two leaders exchange only shared updates and their count and binding."""
    if opt.rank == 0:
        bindings = [None, None]
        dist.all_gather_object(bindings, (hash_tensors(origin.items()), count), group=leaders)
        require(bindings[0][0] == bindings[1][0], "Sites started from different shared weights")
        total = sum(n for _, n in bindings)
        require(total > 0, "No shared examples")
        for name, old in origin.items():
            new = opt.w[name][:88]
            start = old.to(device=new.device, dtype=torch.float32)
            # Accumulate A then B on both leaders before rounding once to BF16.
            delta = new.float().sub_(start)
            updates = [torch.empty_like(delta) for _ in bindings]
            dist.all_gather(updates, delta, group=leaders)
            for update, (_, examples) in zip(updates, bindings, strict=True):
                start.add_(update, alpha=examples / total)
            new.copy_(start)
            del delta, updates, update, start
    for name, tensor in opt.w.items():
        dist.broadcast(tensor[:88], src=first, group=opt.group)
        local = tensor[:88].chunk(4)[opt.rank]
        opt.state["shared", name][0].copy_(local)


def export(opt, folder, site):
    folder.mkdir(parents=True, exist_ok=False)
    parts = {}
    for policy, name in (("shared", "shared"), ("private", "private_" + site[-1])):
        path = folder / (name + ".safetensors")
        save_file(opt.snapshot(policy), path)
        parts[name] = descriptor(name, sha(path))
    manifest = dict(BASE, components=parts, bundle=fingerprint(parts), deployments={site: DEPLOYMENTS[site]})
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def train(args):
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    timeout = timedelta(hours=6)
    dist.init_process_group("nccl", timeout=timeout)
    require(dist.get_world_size() == 8, "Use four GPUs at each of two sites")
    rank = dist.get_rank()
    index = rank // 4
    site = ("site_a", "site_b")[index]
    groups = [dist.new_group(list(range(i, i+4)), timeout=timeout) for i in (0, 4)]
    group = groups[index]
    leaders = dist.new_group([0, 4], timeout=timeout)
    require(not (args.output / site).exists(), "Choose a fresh output")
    request = dict(model=BASE["base_model"], revision=BASE["base_revision"], local_path=args.base)
    selected = [str(base_path(request)) if rank % 4 == 0 else None]
    dist.broadcast_object_list(selected, src=index*4, group=group)
    root = Path(selected[0])
    tok = AutoTokenizer.from_pretrained(root)
    rounds = batches(args.data / site, tok)
    opt = Optim(load(root), group)
    for number, block in enumerate(rounds, 1):
        origin = opt.snapshot("shared") if opt.rank == 0 else None
        count = 0
        for _, policy, rows in block:
            for example in rows[opt.rank::4]:
                opt.backward(example, len(rows))
            opt.update(policy)
            if policy == "shared":
                count += len(rows)
        synchronize(opt, origin, count, leaders, index * 4)
        if opt.rank == 0:
            print(site, "completed round", number, flush=True)
    if opt.rank == 0:
        export(opt, args.output / site, site)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", type=Path, help="Optional verified local base snapshot")
    train(parser.parse_args())
