"""Qwen expert loading and site-local optimizer sharding."""
from collections import defaultdict
import hashlib
import json
import math

from safetensors import safe_open
import torch
import torch.distributed as dist

LAYERS = (46, 47)
SLICES = {"shared": slice(0, 88), "private": slice(88, 128)}


def names():
    return [f"model.layers.{layer}.mlp.experts.{projection}"
            for layer in LAYERS for projection in ("gate_up_proj", "down_proj")]


def unpack(name):
    """Locate an individual checkpoint projection in the packed training parameter."""
    fields = name.split(".")
    if len(fields) != 8 or fields[-1] != "weight":
        raise ValueError(f"Unexpected checkpoint key {name}")
    projection = fields[6]
    packed = "down_proj" if projection == "down_proj" else "gate_up_proj"
    section = {"gate_proj": slice(0, 768), "up_proj": slice(768, 1536), "down_proj": slice(None)}
    return int(fields[5]), ".".join(fields[:5] + [packed]), section[projection]


def hash_tensors(pairs):
    h = hashlib.sha256()
    for name, parameter in pairs:
        h.update(name.encode())
        for block in parameter.detach().reshape(-1).split(8 * 1024**2):
            h.update(block.contiguous().view(torch.uint8).cpu().numpy())
    return h.hexdigest()


def load(base):
    from transformers import AutoModelForCausalLM, AutoConfig

    config = AutoConfig.from_pretrained(base)
    layout = (config.num_hidden_layers, config.hidden_size, config.moe_intermediate_size,
              config.num_experts, config.num_experts_per_tok)
    if layout != (48, 2048, 768, 128, 8):
        raise ValueError(f"Unexpected Qwen layout {layout}")
    config.use_cache = False
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(
            config, dtype=torch.bfloat16, attn_implementation="sdpa", experts_implementation="grouped_mm")
    model.to_empty(device=torch.device("cuda", torch.cuda.current_device()))
    # Rotary buffers are derived from the config and absent from the weight index.
    model.model.rotary_emb = type(model.model.rotary_emb)(config=config).cuda()
    model.requires_grad_(False).eval()
    params = dict(model.named_parameters())
    loaded = defaultdict(int)
    mapping = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    with torch.no_grad():
        for file in sorted(set(mapping.values())):
            with safe_open(base / file, framework="pt", device="cpu") as tensors:
                for key in tensors.keys():
                    if mapping[key] != file:
                        raise ValueError(f"Incorrect shard for {key}")
                    if ".mlp.experts." in key:
                        index, name, section = unpack(key)
                        dest = params[name][index, section]
                    else:
                        name, dest = key, params[key]
                    data = tensors.get_tensor(key)
                    if dest.shape != data.shape or data.dtype != dest.dtype or data.dtype != torch.bfloat16:
                        raise ValueError(f"Invalid parameter {key}")
                    dest.copy_(data, non_blocking=True)
                    loaded[name] += data.numel()
            torch.cuda.synchronize()
    if loaded != {n: p.numel() for n, p in params.items()} or any(b.is_meta for b in model.buffers()):
        raise ValueError("Incomplete base model")
    for name in names():
        params[name].requires_grad_(True)
    return model


class Optim:
    """Shard FP32 master weights and both Adam moments over four site workers."""

    def __init__(self, net, group):
        self.group = group
        self.net = net
        self.rank = dist.get_rank(group)
        if dist.get_world_size(group) != 4:
            raise ValueError("Expected four workers per site")
        params = dict(net.named_parameters())
        self.w = {key: params[key] for key in names()}
        self.steps = {policy: 0 for policy in SLICES}
        self.state = {}
        for policy, selection in SLICES.items():
            for name, tensor in self.w.items():
                local = tensor.detach()[selection].chunk(4)[self.rank].float()
                self.state[policy, name] = [local, torch.zeros_like(local), torch.zeros_like(local)]

    def snapshot(self, policy):
        return {key: t.detach()[SLICES[policy]].cpu().contiguous() for key, t in self.w.items()}

    def backward(self, example, divisor):
        tokens, positions, targets = example
        ids = torch.tensor([tokens[:-1]], device="cuda")
        hidden = self.net.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        logits = self.net.lm_head(hidden[positions]).float()
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor(targets, device="cuda"))
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss")
        (loss / divisor).backward()

    @torch.no_grad()
    def update(self, policy):
        selection = SLICES[policy]
        grads = {}
        for name, weight in self.w.items():
            source = weight.grad[selection] if weight.grad is not None else torch.zeros_like(weight[selection])
            reduced = torch.empty_like(source.chunk(4)[0], dtype=torch.float32)
            dist.reduce_scatter_tensor(reduced, source.float(), group=self.group)
            weight.grad = None
            del source
            grads[name] = reduced
        squared = sum(g.square().sum() for g in grads.values())
        dist.all_reduce(squared, group=self.group)
        if not torch.isfinite(squared) or squared <= 0:
            raise FloatingPointError("Invalid gradient norm")
        scale = max(1.0, math.sqrt(squared.item()))
        self.steps[policy] += 1
        step = self.steps[policy]
        for name, weight in self.w.items():
            grad = grads.pop(name).div_(scale)
            master, m, v = self.state[policy, name]
            m.lerp_(grad, 0.1)
            v.mul_(0.999).addcmul_(grad, grad, value=0.001)
            denom = v.sqrt().div_(math.sqrt(1 - 0.999**step)).add_(1e-8)
            master.addcdiv_(m, denom, value=-5e-6 / (1 - 0.9**step))
            dist.all_gather_into_tensor(weight[selection], master.bfloat16(), group=self.group)
