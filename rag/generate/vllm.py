"""Greedy generation from the exact token sequences checked during packing."""
from ..registry import register


@register("generate", "vllm")
class VLLM:
    def run(self, inputs, cfg):
        from vllm import LLM, SamplingParams

        seed = cfg["_ctx"]["seed"]
        model = LLM(model=cfg["model"], revision=cfg.get("revision"), seed=seed,
                    tensor_parallel_size=cfg["tensor_parallel_size"], max_model_len=32768,
                    dtype="bfloat16", enforce_eager=True, enable_prefix_caching=True,
                    max_num_seqs=64, gpu_memory_utilization=0.90, language_model_only=True,
                    disable_log_stats=True, trust_remote_code=False)
        params = SamplingParams(temperature=0, max_tokens=1024, seed=seed)
        outputs = []
        for start in range(0, len(inputs), 256):
            group = inputs[start:start + 256]
            prompts = [{"prompt_token_ids": p["prompt_token_ids"]} for p in group]
            for item, result in zip(group, model.generate(prompts, params, use_tqdm=False), strict=True):
                if list(result.prompt_token_ids) != item["prompt_token_ids"]:
                    raise RuntimeError(f"Prompt changed for {item['qid']}")
                answer = result.outputs[0]
                outputs.append(dict(qid=item["qid"], doc_labels=item["doc_labels"], doc_ids=item["doc_ids"],
                                    text=answer.text, finish_reason=answer.finish_reason))
        return outputs
