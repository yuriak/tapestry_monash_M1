# Sovereign Evidence Assistant

**Project Tapestry · Milestone 1 · Monash University**

A clinical study may report several follow-up visits. A contract may give each party a different deadline. In both cases, a useful answer has to identify the right event or obligation and point the reader to the passage that establishes it.

The Sovereign Evidence Assistant uses **retrieval-augmented generation (RAG)** to answer medical and legal questions over a collection of documents supplied by the user. It returns an answer together with references to the passages it cites. A reader can follow those references back to the original collection to check the answer.

Different institutions may also need a generator adapted to their own material. The assistant supports **federated mixture of experts (FedMoE)**, which combines expert weights shared across sites with expert weights specific to one site. Each site supplies its own authorized collection independently of how the generator is configured.

[System architecture](#system-architecture) · [Quick start](#quick-start) · [Data format](#prepare-your-data) · [Evaluation results](#evaluation-results)

## System architecture

![The original question goes directly to the context builder. Search uses the question as written or routes it through a rewriter. Retrieval and reranking share the search query. The base or FedMoE generator answers from the assembled context, and the parser links citations to source passages.](figures/system_architecture.svg)

*Figure 1. Blue boxes mark the two points where the processing path can change. The original question always reaches the generator alongside the retrieved evidence.*

Consider a question from the [example collection](examples/corpus.jsonl).

> Under the Saltmarsh Library Charter, how long does a reader have to challenge a borrowing suspension?

The charter mentions two deadlines. One applies to the reader filing a challenge, the other to the panel issuing a decision. Both passages are relevant to the subject. Only one answers the question.

### Query preparation

The assistant keeps the original question for the final answer. For search, it can use the question directly or pass it through a **query rewriter**. A rewrite can draw attention to the actor and action that matter here, such as the reader filing a challenge. The retriever and reranker use the same search query.

### Retrieval and reranking

The **dense retriever** compares the query with passages in the authorized corpus using their vector representations. Task-specific filters can narrow the search to a particular document or jurisdiction. In the charter example, both deadline clauses could enter the candidate set.

The **reranker** then reads each candidate together with the query and scores its relevance. The distinction between *filing a challenge* and *issuing a decision* matters at this step. The [QReason module](qreason/README.md) describes how the rewriter and reranker work together.

### Context and answer generation

The **context builder** labels the highest-ranked passages and places them alongside the original question and any answer choices. If the prompt is too long, it drops the lowest-ranked passages first. The search rewrite stays out of the evidence.

The **generator** reads this context and produces an answer with citation labels. A base generator uses its original weights. A [FedMoE generator](fedmoe/README.md) uses the same backbone with shared and site-specific experts. Both receive the same kind of prompt.

### Citation resolution

The **answer parser** extracts the answer and maps citation labels back to the original passage IDs. In the charter example, a reader can check the filing deadline in `charter-01` and distinguish it from the panel's response period in `charter-02`.

## Inference profiles

The repository provides two configurations of this pipeline. Both accept the same input files, use the same dense retriever and return the same output fields.

| Profile | Search query | Passage scoring | Answer generation |
|---|---|---|---|
| [Native](configs/native.yaml) | Original question | Base reranker | Base generator |
| [Tapestry](configs/tapestry.yaml) | QReason rewrite | QReason reranker | Shared experts and one site's private experts |

Each profile retrieves up to 100 eligible passages and passes up to ten reranked passages to the generator. Switching profiles changes the search and generation components. The caller supplies the authorized corpus in either case.

## Models and checkpoints

Both profiles use the same embedding model and start from the same generator checkpoint. The configuration files pin the model revisions. Follow the links below for the corresponding weights and component packages.

| Component | Model or package | Used by |
|---|---|---|
| Query rewriting | [Llama 3.1 8B QReason Rewriter](qreason/README.md#public-checkpoints-and-dataset) | Tapestry |
| Dense retrieval | [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B/tree/5cf2132abc99cad020ac570b19d031efec650f2b) | Both |
| Passage reranking | [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/e61197ed45024b0ed8a2d74b80b4d909f1255473) | Native |
| Passage reranking | [QReason Qwen3 Reranker](qreason/README.md#public-checkpoints-and-dataset) | Tapestry |
| Generator backbone | [Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe) | Both |
| Expert weights | [Tapestry-Qwen3-30B-A3B-Instruct-2507-FedMoE](https://huggingface.co/minghanw/Tapestry-Qwen3-30B-A3B-Instruct-2507-FedMoE) | Tapestry |

## Quick start

Use Python 3.11 with CUDA and the packages in [requirements.txt](requirements.txt). The default configuration uses four GPUs for generation. Check [hardware and storage](#hardware-and-storage) before downloading the weights.

Run commands from the repository root. The supplied [corpus](examples/corpus.jsonl) and [questions](examples/queries.jsonl) describe a fictional clinic study and a library charter. Neither command requires answer labels.

### Native

Run the base pipeline with the weights from the Hugging Face Hub. This profile needs no site components.

```bash
python inference.py \
    --config configs/native.yaml \
    --corpus examples/corpus.jsonl \
    --queries examples/queries.jsonl \
    --output native.jsonl
```

### Tapestry

Set `QREASON_NAMESPACE` to the Hugging Face publisher shared by the [two QReason checkpoints](qreason/README.md#public-checkpoints-and-dataset). Use only the part before the slash in the model ID. The model names and full revisions are pinned in the profile.

The [Tapestry profile](configs/tapestry.yaml) pins the expert weights on Hugging Face. The assembler downloads the manifest, shared experts and only the private experts for the configured site. To use a local copy, see [component sources](fedmoe/README.md#where-files-come-from).

```bash
export QREASON_NAMESPACE="<publisher>"
python inference.py \
    --config configs/tapestry.yaml \
    --corpus examples/corpus.jsonl \
    --queries examples/queries.jsonl \
    --output tapestry.jsonl
```

On the first run, the assistant verifies the base and expert files, assembles the generator and caches the resulting model. See [assembly and storage](fedmoe/README.md#assemble-a-generator) for an independent export command.

### Inspect the output

Open `native.jsonl` or `tapestry.jsonl` and find the record with `qid` set to `challenge-deadline`. Look up each ID in `citations` in the [corpus](examples/corpus.jsonl) and check which party the cited deadline applies to. See [answers and citations](#answers-and-citations) for the full output format.

### Switch sites

The Tapestry profile defaults to `site_a`. To use site B, change this line in `configs/tapestry.yaml`.

```yaml
deployment: site_b
```

Run the same Tapestry command again. The two sites share a base and a set of expert weights. Each loads only its own private component. Use the [access guidelines](#access-and-limitations) to keep document collections and caches separate.

## Prepare your data

Each invocation reads one UTF-8 corpus file and one UTF-8 query file. Put one JSON object per line. To process another collection, pass a different pair of files and choose a separate output path.

### Documents

Supply only passages the caller may access. Each passage needs a unique string `doc_id` and nonempty `text`. You can also provide a `title` and a `meta` object.

```json
{"doc_id":"charter-01","text":"Under the fictional Saltmarsh Library Charter, a reader may challenge a borrowing suspension by writing to the review panel within fourteen calendar days."}
{"doc_id":"charter-02","text":"The fictional Saltmarsh Library Charter gives the review panel thirty days to issue a written decision after receiving a challenge."}
```

If you split a long document into passages, assign each a distinct `doc_id`. Keep the source document identifier in `meta.parent_id` for tasks that restrict retrieval by source.

### Questions

Each question needs a unique string `qid` and a nonempty `question`. The default answer type is free text.

```json
{"qid":"challenge-deadline","question":"Under the Saltmarsh Library Charter, how long does a reader have to challenge a borrowing suspension?"}
```

| `qtype` | Expected answer | Additional input |
|---|---|---|
| `free` | Short free text | Optional metadata |
| `yesno` | Yes or No | Optional metadata |
| `mc` | One letter from A through D | `choices` object with keys `A`, `B`, `C` and `D` in display order |
| `label3` | One of three task labels | Use `--task ei` or `--task contract` with source metadata |

### Task-specific settings

The optional `--task` flag applies to the entire query file. Use separate invocations for tasks with different filter rules.

| Task | What to supply |
|---|---|
| `general` | Default for a collection without task-specific prompts |
| `ei`, `contract` | Match `meta.source` on each question to `meta.parent_id` on passages |
| `housing` | Supply `meta.state` on both sides to restrict retrieval to the same state |
| `bio`, `bar`, `legal` | Biomedical, bar exam or legal questions with the appropriate domain prompt |

The filters apply before retrieval. For example, with `--task contract`, a question about one agreement can retrieve passages only from that agreement.

### Answers and citations

Output follows the input question order. Each line contains three fields.

| Field | Meaning |
|---|---|
| `qid` | Original question ID |
| `answer` | Parsed answer, or `null` when the response cannot be parsed |
| `citations` | Original document IDs in citation order, with duplicates removed |

A label such as `[D2]` refers to the second passage shown to the generator. It maps to that passage's `doc_id`, regardless of its position in the input file. An empty list means the response contained no valid citation labels. Review the source passages to check whether they support the answer.

## Evaluation results

### Answer quality

| Domain | Benchmark | Metric | Native | Tapestry |
|---|---|---|---:|---:|
| Biomedical | Evidence Inference | Macro-F1 | 85.04 | 87.94 |
| Biomedical | mini-BioASQ | Correctness | 86.99 | 85.15 |
| Legal | ContractNLI | Macro-F1 | 67.87 | 69.82 |
| Legal | Bar Exam QA | Accuracy | 63.25 | 60.68 |
| Legal | Housing QA | Accuracy | 60.09 | 60.81 |
| Legal | Legal RAG Bench | Correctness | 72.00 | 81.00 |
| **Overall** | **Six benchmarks** | **Mean** | 72.54 | 74.23 |

Results pool questions from both sites. Macro-F1 uses pooled class counts. The overall mean gives equal weight to the six benchmarks. Values are expressed as percentages. Blank cells indicate pending results.

### Evidence grounding

| Benchmark | Metric | Native | Tapestry |
|---|---|---:|---:|
| mini-BioASQ | Groundedness | 94.77 | 94.91 |
| Legal RAG Bench | Groundedness | 83.00 | 85.00 |

Groundedness measures whether the supplied passages support the response. It is reported separately over valid judgments and does not enter the six-benchmark mean.

## Training and adaptation

- [QReason](qreason/README.md) explains query rewriting, passage scoring and the two LoRA training examples.
- [Federated experts](fedmoe/README.md) covers routing, site-local updates, shared aggregation and component export.
- The [Granite example](fedmoe/examples/fictionalqa/README.md) uses [Tapestry-FictionalQA](https://huggingface.co/datasets/minghanw/Tapestry-FictionalQA) to measure closed-book recall at two sites.

## Hardware and storage

Use matching CUDA builds of PyTorch, TorchVision, TorchCodec and vLLM. The reference environment uses CUDA 12.9 wheels. Configure `models.generator.tensor_parallel_size` for the available GPUs. The generator uses greedy decoding with thinking disabled and reserves up to 1,024 of the 32,768 tokens for the response.

Allow about 61 GB of disk space for the generator base, plus the retrieval and reranking models. Tapestry also needs the rewriter, about 2.42 GB for one expert pair and up to 61 GB per assembled model on filesystems without copy-on-write support. GPU memory requirements also depend on prompt length and concurrency.

## Access and limitations

Use a separate authorized corpus for each access boundary and set a distinct `authorization_scope` in the configuration. The scope separates cache entries. It cannot restrict access to documents already present in the supplied corpus. Protect cache directories and output files, which can contain document IDs, question metadata, embeddings and answers.

The system may retrieve irrelevant passages, miss useful evidence or generate unsupported claims. A citation identifies a passage for inspection. It does not guarantee correctness.

## References

- [QReason paper and implementation](qreason/README.md#how-qreason-works)
- [Model and dataset sources](qreason/README.md#public-checkpoints-and-dataset)
- [Granite and FictionalQA sources](fedmoe/examples/fictionalqa/README.md)
