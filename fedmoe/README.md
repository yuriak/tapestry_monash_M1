# Federated mixture of experts

The two sites use the same Qwen3 backbone. At each adapted layer, some experts learn from updates contributed by both sites. The remaining experts belong to one site. Both sets can contribute to a token, even when the current training example can update only one set.

[Assemble a generator](#assemble-a-generator) · [How training works](#federated-training) · [Train with your own data](#train-with-your-own-data)

## Architecture

![A frozen router selects eight experts per token. Site A and site B merge their shared updates while retaining separate private rows. Each complete generator uses the shared rows and one site's private rows.](figures/federated_moe.svg)

*Figure 1. (a) A routing example within one adapted block. Dark marks indicate eight active experts. (b) The dashed arrows carry shared updates and counts to aggregation and return the merged weights. (c) The orange and green components belong to different deployments.*

### Expert partitioning

In each adapted block, the 128 experts form two sets. The partition refers to the expert index, independent of the token's position in the input.

| Expert rows | Count | Parameters at site A | Parameters at site B |
|---|---:|---|---|
| 0–87 | 88 | Shared | Shared |
| 88–127 | 40 | Private A | Private B |

The Qwen training example adapts blocks 46 and 47, using zero-based numbering. It updates full gate, up and down projection matrices. The attention layers, router, embeddings and remaining parameters stay frozen.

### Routing and updates

Let $h$ be a token's hidden state and $g(h)$ the frozen router logits. The router selects the eight highest-scoring experts across all 128 rows.

$$
\mathcal{K}(h)=\operatorname{Top8}\big(g(h)\big), \qquad
y_s(h)=\sum_{i\in\mathcal{K}(h)}\alpha_i(h)\,E_{s,i}(h).
$$

Here $E_{s,i}$ is expert $i$ at site $s$ and $\alpha_i$ is its native routing weight. The mix of shared and private experts can vary by token. The model uses the site's current weights for both groups during the forward pass.

The training file determines which rows can change. For example, a shared example may activate private expert 94. That expert contributes to the output, while its weights and Adam moments stay fixed for that step.

## Model components

The [base inventory](base.json) pins the [Qwen3-30B-A3B-Instruct-2507 snapshot](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe), including the tokenizer, template, model index and weight shards.

The [Tapestry-Qwen3-30B-A3B-Instruct-2507-FedMoE](https://huggingface.co/minghanw/Tapestry-Qwen3-30B-A3B-Instruct-2507-FedMoE) package contains complete BF16 expert tensors. The following sizes use decimal GB.

| File | Contents | Required for |
|---|---|---|
| `manifest.json` | Base identity, file digests, tensor shapes and site mappings | Both sites |
| `shared.safetensors` | Shared projections, about 1.66 GB | Both sites |
| `private_a.safetensors` | Site A projections, about 0.755 GB | `site_a` |
| `private_b.safetensors` | Site B projections, about 0.755 GB | `site_b` |

The shared component is identical for both sites. A complete deployment requires the matching manifest, shared file and exactly one private file. A package directory can contain both private files. The assembler reads only the pair required for the requested site.

## Assemble a generator

For application use, [inference.py](../inference.py) assembles the model automatically. To export a separate model directory, use the [inference requirements](../requirements.txt) or the [FedMoE requirements](requirements.txt) and run from the repository root.

```bash
python -m fedmoe.assemble --deployment site_a --output ./models/tapestry_site_a
```

Both entry points default to `site_a`. To export site B, pass `--deployment site_b` and a fresh output directory. To run inference with site B, set `deployment: site_b` in [tapestry.yaml](../configs/tapestry.yaml).

### Where files come from

- **Hugging Face (default).** [tapestry.yaml](../configs/tapestry.yaml) pins the [expert package revision](https://huggingface.co/minghanw/Tapestry-Qwen3-30B-A3B-Instruct-2507-FedMoE/tree/37c0df59d45790afb580996033e4a733536518f6) and its bundle digest. The assembler requests the manifest and the two files for the selected site.
- **Local package.** Set `components.local_path` to a directory containing the manifest, shared file and appropriate private file. This path takes precedence over the Hub. Keep `components.bundle` pinned to the trusted manifest's `bundle` value.
- **Local base.** Set `models.generator.local_path` to the full pinned snapshot. Keep the base ID and revision in the profile. For offline operation, stage all required models first and set `HF_HUB_OFFLINE=1`.

### What happens during assembly

1. Verify the site, component identities, file digests, tensor keys, shapes and data types.
2. Split each packed gate/up row into gate and up projections. Map the down projection separately. Each of the two adapted blocks receives 128 complete expert rows, covering 768 matrices in total.
3. Write changed shards to a temporary directory. Clone or copy untouched files independently of the base cache.
4. Verify the written tensors and expose the model directory. Cache entries bind the site, base and both component digests.

Allow about 61 GB of disk space for the base, 2.42 GB for one component pair and up to another 61 GB for each assembled model. The full two-site component package occupies about 3.17 GB. Copy-on-write support can reduce the extra space needed for each export.

## Federated training

### Local objective

Each step contains examples from exactly one policy. The model uses its own chat template. The objective includes assistant content and the end-of-sequence token. Tokens in system and user messages provide context. Each example contributes equally, irrespective of answer length.

For a batch $B$ and supervised positions $A_x$ of example $x$, the loss is

$$
\mathcal{L}(B)=-\frac{1}{|B|}\sum_{x\in B}
\frac{1}{|A_x|}\sum_{t\in A_x}\log p_\theta(x_t\mid x_{<t}).
$$

The optimizer partitions rows by policy. A shared step updates shared rows and their optimizer state. A private step updates only the local private rows and their state. Inactive moments and step counters remain unchanged. The implementation uses four workers per site to shard the FP32 master weights and Adam moments.

### Shared aggregation

At round $r$, sites A and B begin from the same shared expert weights $W^r$. Site $s$ processes $n_s$ shared examples and produces a shared update $\Delta_s=W_s^{\mathrm{local}}-W^r$.

$$
W^{r+1}=W^r+\frac{n_A\Delta_A+n_B\Delta_B}{n_A+n_B}.
$$

The weights depend on actual shared example counts. Private examples do not contribute to those counts. The site leaders check that the starting weights agree, exchange the counts and shared deltas, and merge in FP32 before rounding back to BF16. Private parameters, gradients and Adam moments stay within their site groups.

### Training settings

| Parameter | Value |
|---|---|
| Communication rounds | 10 |
| Presentations | One pass per site across all rounds |
| Batch size per site | Up to 8 examples |
| Optimizer | Adam with FP32 arithmetic and zero weight decay |
| Learning rate | `5e-6` |
| Gradient norm limit | 1 |
| Maximum conversation length | 32,768 tokens |

## Train with your own data

Use [requirements.txt](requirements.txt) in a training environment. Prepare four UTF-8 JSONL files.

```text
conversations/
├── site_a/
│   ├── shared.jsonl
│   └── private.jsonl
└── site_b/
    ├── shared.jsonl
    └── private.jsonl
```

Each line contains a `messages` list of objects with `role` and `content`. An optional system message precedes alternating user and assistant turns. End with an assistant answer. Supply at least ten examples per partition so that every round has examples of both policies. The [Tapestry-FictionalQA training files](https://huggingface.co/datasets/minghanw/Tapestry-FictionalQA) use this format.

Run the following command from the repository root to simulate both sites on one host. It requires eight high-memory, BF16-capable CUDA devices. Ranks 0–3 form site A and ranks 4–7 form site B. Each worker holds the full base model, so allow additional memory for activations and optimizer shards.

```bash
torchrun --standalone --nproc-per-node=8 --module fedmoe.train \
    --data ./conversations --output ./outputs/qwen
```

Each site's output folder contains its manifest, shared weights and its own private weights. For assembly, set `components.local_path` to that folder, set `components.bundle` from its manifest and choose the corresponding site. Keep real site-specific weights local.

## Scope and limitations

The policy controls which expert rows can be updated or exchanged. Shared updates may still encode information about local data. This procedure supplies no formal confidentiality guarantee. Document access must be managed independently.

The [Granite example](examples/fictionalqa/README.md) uses a smaller model to explore which facts each endpoint can recall. It has its own architecture and training recipe.

[Back to the system guide](../README.md)
