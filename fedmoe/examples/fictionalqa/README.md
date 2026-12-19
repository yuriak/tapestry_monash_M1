# Closed-book recall with FictionalQA

Can a fact learned at one site be recalled at the other? This example trains two copies of [Granite 3.1 3B A800M Instruct](https://huggingface.co/ibm-granite/granite-3.1-3b-a800m-instruct/tree/a02780686e08a03fe0d2679a293b5c74a90efa89). Both answer the same questions without a retriever or documents. Comparing the two answers for each question separates local recall from transfer between sites.

The [federated training guide](../../README.md) describes the shared and private expert mechanism. This smaller example has its own architecture, training schedule and evaluation protocol.

## Prepare the data

[Tapestry-FictionalQA](https://huggingface.co/datasets/minghanw/Tapestry-FictionalQA) contains the two-site training split and evaluation questions derived from [FictionalQA](https://huggingface.co/datasets/jwkirchenbauer/fictionalqa/tree/131cb74fdc3e601b5e896ed768ad9852ea35a8f9). Run this command from the repository root to download the prepared files.

```bash
hf download minghanw/Tapestry-FictionalQA --repo-type dataset \
    --revision 6c1d43416e3335615a5a64bd3daf867ee4d3aaf0 \
    --local-dir .cache/Tapestry-FictionalQA
```

| Training file | Facts | Conversation rows |
|---|---:|---:|
| `site_a/shared.jsonl` | 276 | 1,104 |
| `site_a/private.jsonl` | 275 | 1,100 |
| `site_b/shared.jsonl` | 275 | 1,100 |
| `site_b/private.jsonl` | 272 | 1,088 |
| **Total** | **1,098** | **4,392** |

Each row contains a `messages` list with a system instruction, a question and an answer. Four consecutive rows describe one fact. Keep their order and any repeated wording. The trainer uses the position of a row to identify the fact and its view.

## Train the two endpoints

Use the [Granite training requirements](requirements.txt) and two high-memory BF16 CUDA GPUs. The trainer uses the packed Granite expert tensors in Transformers 4.51.3. Run from the repository root.

```bash
torchrun --standalone --nproc-per-node=2 fedmoe/examples/fictionalqa/train.py \
    --data .cache/Tapestry-FictionalQA --output outputs/granite
```

Each site sees each of its four views twice per fact. This gives 8,784 presentations across both sites over ten communication rounds. The trainer shuffles facts within each site, policy and view, then groups up to eight examples per update.

- **Routing.** All 32 layers retain the native top-eight router over 40 experts. Rows 0–27 are shared and rows 28–39 belong to the local site.
- **Local updates.** Only the partition assigned to the batch can change. The trainer uses Adam with learning rate `1e-5`, clips the gradient norm at one and tracks BF16 rounding residuals.
- **Communication.** The two sites average shared updates in proportion to the number of shared examples processed in the round. Each site retains its private rows. The trainer saves each endpoint in a separate folder.

## Evaluate recall

Use the [inference requirements](../../../requirements.txt) for evaluation. vLLM loads the two endpoints in succession on one GPU.

```bash
python fedmoe/examples/fictionalqa/evaluate.py \
    --data .cache/Tapestry-FictionalQA/evaluation.jsonl --models outputs/granite
```

Both endpoints answer all 195 questions. Only the question and a short-answer instruction reach the model. Decoding is greedy with a 64-token limit. The evaluator compares the full generated answer with the reference after Unicode NFKC normalization, lowercasing, replacement of punctuation by spaces and whitespace normalization. Empty answers count as errors.

The **owner** is the site that trained on the fact. The **peer** is the other site. Their roles depend on the question. For a fact trained at site B, the answer from B contributes to owner recall and the answer from A contributes to peer recall.

| Fact policy | Owner responses | Peer responses |
|---|---:|---:|
| Shared | 104 | 104 |
| Private | 91 | 91 |

Report exact-match accuracy separately for each of these four groups. The 390 responses measure recall of rephrased training facts. They cannot establish generalization to unseen facts or guarantee confidentiality.

[Back to the system guide](../../../README.md)
