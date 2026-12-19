# Llama query rewriting and Qwen reranking

**Built with Llama.** Both public checkpoints include the complete BF16 weights and tokenizer.
The model cards describe intended use and licensing.

## Public checkpoints and dataset

Find the three repositories under the same Hugging Face publisher. Verify each revision against the table before downloading. Set `QREASON_NAMESPACE` to the publisher's account or organization, the part before the slash in a Hub ID. Both inference and the training examples use this setting.

| Artifact | Find on the Hub | Pinned revision |
|---|---|---|
| Llama 3.1 8B rewriter | [Llama-3.1-8B-QReason-Rewriter](https://huggingface.co/models?search=Llama-3.1-8B-QReason-Rewriter) | `71501d876d68d4e0dc6326d6f36bba0e2badbf26` |
| Qwen3 0.6B reranker | [Llama-QReason-Qwen3-Reranker-0.6B](https://huggingface.co/models?search=Llama-QReason-Qwen3-Reranker-0.6B) | `c9926d958a4fa33277aae4cd8a22e4ef301005f8` |
| Training groups | [Llama-QReason-Reranking-Train](https://huggingface.co/datasets?search=Llama-QReason-Reranking-Train) | `04512c57315c9f59fdd248cff4ab4d23af892541` |

Replace `<publisher>` with the verified publisher in your shell.

```bash
export QREASON_NAMESPACE="<publisher>"
```

[Search a corpus](#search-a-corpus) with the two checkpoints or [prepare training data](#training-data)
for the fine-tuning examples.

## How QReason works

[**QReason: Query-Focused Decoupled Chain-of-Thought for Efficient Passage Reranking**](https://aclanthology.org/2026.emnlp-main.1356/)
by Yang Zhang, Wenhan Liu, Qiannan Zhu, Mingming Li and Yuanfei Huang (EMNLP 2026)
separates interpreting the question from ranking passages. When a long candidate list is
split into overlapping groups, the rewriter only needs to work once. Every group receives
the same description of what would count as relevant evidence.

![QReason's two training stages on the left, a single rewrite reused across ranking windows in the middle, and repeated reasoning in each window on the right.](qreason-figure-2.png)

*Figure 2 from [Zhang et al. (2026), p. 30905](https://aclanthology.org/2026.emnlp-main.1356.pdf#page=4).
Cropped from the original PDF under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

The paper trains the rewriter in two stages.

1. **Supervised training.** A teacher sees a question and known relevant passages.
   It creates example rewrites that explain which evidence would help answer the question.
   The rewriter learns from these examples.
2. **Reinforcement learning.** The rewriter sees only the question and samples several rewrites.
   A frozen reranker measures how highly relevant passages rank using NDCG@10.
   A separate judge checks whether each rewrite agrees with the known evidence.
   The combined reward guides updates to the rewriter.

### How this implementation uses the rewrite

The paper ranks groups of passages together. Here, **Llama writes one search query and Qwen
scores each passage independently**. For example, with 100 candidates the system generates
one rewrite and computes 100 scores. The inference command sorts those scores directly.
The [training examples](#two-independent-fine-tuning-examples) illustrate a simplified
reward with a frozen Qwen and a separate way to fine-tune Qwen.

## Search a corpus

Run the Tapestry profile from the repository root with the [inference requirements](../requirements.txt)
and the [site component package](../fedmoe/README.md#model-components). The two QReason
checkpoints require about 18 GB of downloads in addition to the embedding model and generator.

```bash
python inference.py --config configs/tapestry.yaml \
    --corpus examples/corpus.jsonl --queries examples/queries.jsonl \
    --output tapestry.jsonl
```

The [example questions](../examples/queries.jsonl) use general prompts. To search a biomedical
collection, use `--task mini_bioasq`. For trial outcomes, use `--task evidence_inference`
and supply the [source metadata](../README.md#task-specific-settings).
The other inference tasks use the general QReason instructions.

### What reaches the generator

1. Llama reads the original question and any answer choices. It generates one search query
   with greedy decoding.
2. Qwen3-Embedding-4B retrieves up to 100 passages using the rewritten query. Source and state
   filters constrain the candidate set before ranking.
3. The Qwen reranker receives that same rewrite and each candidate passage. Its score is
   the final-token logit for `yes` minus the logit for `no`. Higher values rank first.
   Ties preserve candidate order. Scores are uncalibrated and should be compared within a question.
4. The generator receives the **original question and choices** with up to ten ranked passages.
   The output file contains `qid`, `answer` and `citations`. The rewrite and ranking scores
   are intermediate values.

Long inputs are shortened by retaining text from both ends. Generated search terms can include
incorrect names or propositions. Inspect the original documents before using them as evidence.
For long inputs, reduce the rewriter or reranker `batch_size` in [tapestry.yaml](../configs/tapestry.yaml).

## Training data

The [Hugging Face dataset](#public-checkpoints-and-dataset)
covers the **16,544 distinct training groups**. Each group appears once.
Evaluation queries are excluded. The dataset card
lists source terms and changes, including contact redaction in 110 groups.

| Task | Groups | Available files |
|---|---:|---|
| `casehold` | 3,584 | Training text and saved rewrites |
| `evidence_inference` | 3,584 | Training text and saved rewrites |
| `mini_bioasq` | 2,080 | Training text and saved rewrites |
| `au_tax` | 832 | Synthetic questions, guidance passages and saved rewrites |
| `il_pcsr_statutes` | 2,304 | Local matching file |
| `il_pcsr_precedents` | 2,112 | Local matching file |
| `judicialmind` | 2,048 | Local matching file |

### Download a task

Run this Python snippet from the repository root. It downloads one ready-to-use training file.

```python
from os import environ
from huggingface_hub import hf_hub_download

hf_hub_download(
    repo_id=f"{environ['QREASON_NAMESPACE']}/Llama-QReason-Reranking-Train",
    repo_type="dataset",
    revision="04512c57315c9f59fdd248cff4ab4d23af892541",
    filename="train/casehold.jsonl",
    local_dir="runs/qreason-data",
)
```

Use `runs/qreason-data/train/casehold.jsonl` in either command below.
For another task, change the filename and `--task` together. Each row contains a
`question`, a saved `search_query`, a `positive` passage, and a list of `negatives`.
Some retrieval negatives are unjudged.

### Working with restricted sources

[IL-PCSR](https://huggingface.co/datasets/Exploration-Lab/IL-PCSR#license--access) restricts
redistribution and [JudicialMind](https://huggingface.co/datasets/judicialmind/legal-training-dataset)
has source-specific restrictions. Their matching files contain only task names and SHA-256
fingerprints. Questions, documents, relevance labels and rewrites stay local.

A matching file alone cannot be used as a training group. Use an authorized copy of
the underlying training data and respect the source terms.

## Two independent fine-tuning examples

Use the [training dependencies](requirements.txt) and start from the repository root.
Each row needs one `positive` passage and a nonempty list of `negatives`.
The two commands start from the published checkpoints and save separate LoRA adapters
and tokenizers. These examples illustrate further fine-tuning. They do not reproduce
the original checkpoint training runs.

```bash
python -m qreason.train rewrite runs/qreason-data/train/casehold.jsonl runs/rewriter-adapter --task casehold
python -m qreason.train rerank runs/qreason-data/train/casehold.jsonl runs/reranker-adapter --task casehold
```

* **Rewriter** reads `question`. This simplified [QReason](https://aclanthology.org/2026.emnlp-main.1356/)
  example samples several rewrites and uses a frozen Qwen to reward high reciprocal rank
  and positive-versus-negative score separation. A policy gradient updates only Llama's adapter.
  Equal rewards within a group give zero learning signal. Reduce `--samples` or `--max-tokens` to save memory.
* **Reranker** reads a prewritten `search_query`. Cross-entropy over the candidate scores
  trains Qwen's adapter to rank the positive first. Llama is unused in this command.

### Use a local adapter

Install PEFT in the inference environment. In [tapestry.yaml](../configs/tapestry.yaml),
add `adapter: runs/rewriter-adapter` under `models.llama_qreason` or
`adapter: runs/reranker-adapter` under `models.qreason_rerank`. Use the adapter
trained for that base model. Remove the adapter entry to restore the published weights.

[Back to the system guide](../README.md)
