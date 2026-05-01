# Phase 7 — Architecture Family Expansion

## Goal

Expand the handle API family by family after Talkie and one normal dense decoder have proven the core design.

Do not add helpers speculatively. Add helpers only when a real architecture port requires them.

## Principle

The API should become a portable handle-based replacement for the graph-building surface used by `src/models/*.cpp`, plus host-managed intrinsics for llama.cpp runtime state.

Use two layers:

```text
1. Generic ggml-like graph ops
2. llama.cpp runtime intrinsics
```

Generic ops handle architecture math. Runtime intrinsics hide details like KV cache, attention masks, recurrent state, backend-specific scheduling, LoRA, cvec, and output handling.

---

# Phase 7A — Mainstream transformer variants

## Targets

Possible targets:

- GPT-2
- Qwen2/Qwen3
- Gemma/Gemma2/Gemma3-style paths
- Phi-style paths
- Mistral-like dense paths

## Likely additions

- LayerNorm with weight and bias.
- Fused QKV projection support.
- Q/K norm helpers.
- More activation variants.
- Softcap/clamp helpers.
- Attention sinks/bias helpers if needed.
- More view/reshape/permute helpers.

## Review point R7A

- [ ] Helpers are generic across transformer variants.
- [ ] Fused vs unfused paths can be represented cleanly.
- [ ] Runtime attention behavior remains host-managed.
- [ ] Graph diffs are understandable.

---

# Phase 7B — MoE

## Targets

Use existing llama.cpp MoE implementations as references, such as Qwen MoE-like or other supported MoE paths.

## Key design question

Should MoE be expressed mostly with low-level ops, or through a high-level host intrinsic?

Likely answer: both eventually.

### Low-level helpers

Potential helpers:

```c
softmax
top_k
argsort or topk routing helper
mul_mat_id
scatter/gather helpers
```

### High-level helper

A host intrinsic may better preserve llama.cpp backend behavior:

```c
lgb_value (*moe_ffn)(...);
```

The intrinsic can hide optimized routing and expert dispatch details.

## Review point R7B

- [ ] MoE routing can be validated and bounded.
- [ ] Expert tensor naming with layer+expert indices is supported.
- [ ] Backend placement remains sane.
- [ ] The API does not expose raw expert tensor memory.

---

# Phase 7C — Encoder / embedding / reranker models

## Targets

- BERT-like models
- embedding models
- rerankers
- T5 encoder path

## Likely additions

- no-cache attention
- bidirectional attention masks
- token type embeddings
- pooling helpers
- CLS helpers
- return pooled embedding
- return rank/classification output

## Review point R7C

- [ ] Output handling is general enough beyond causal LM logits.
- [ ] No-cache/bidirectional attention is host-managed.
- [ ] Pooling behavior can match native implementations.

---

# Phase 7D — Encoder-decoder and cross attention

## Targets

- T5-like encoder-decoder paths
- any architecture requiring cross-attention

## Likely additions

- multiple graph entry points or graph phases
- encoder output handles
- cross-attention inputs
- decoder output helpers

## Review point R7D

- [ ] Multiple graph phases are explicit.
- [ ] Cross-attention state is host-managed.
- [ ] Encoder outputs are represented as handles, not plugin memory.

---

# Phase 7E — Recurrent / SSM / hybrid models

## Targets

- RWKV
- Mamba/Mamba2
- Jamba/hybrid paths
- Kimi-linear-like paths
- other stateful or recurrent models

## Likely additions

Host-managed state APIs:

```c
state_get
state_update
stateful_conv1d
ssm_scan
rwkv_mix or lower-level recurrent helpers
```

Avoid exposing raw recurrent memory to the plugin.

## Review point R7E

- [ ] Recurrent state is host-owned and handle-based.
- [ ] State updates are bounded and validated.
- [ ] Hybrid attention/recurrent models can select the correct host-managed memory path.

---

# Phase 7 deliverables

For each family port:

- [ ] Pick one native architecture as reference.
- [ ] Add only the helpers required for that port.
- [ ] Add declaration diff coverage.
- [ ] Add graph dump/diff coverage.
- [ ] Add logits/checkpoint comparison.
- [ ] Document any topology differences.
- [ ] Revisit whether each new helper belongs in generic ops or runtime intrinsics.

# Overall review point R7

Before moving to sandbox readiness:

- [ ] The API has covered enough model families to reveal major shape/design issues.
- [ ] Helpers are not overly Talkie/LLaMA-specific.
- [ ] Host-owned runtime state boundaries are clear.
- [ ] The ABI has not grown features that are impossible for a baremetal/sandbox backend.
