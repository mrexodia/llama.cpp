# Phase 3.5 — Graph Dump and Diff

## Goal

Make native and plugin-built graphs visible and comparable.

This phase should happen before Talkie parity is declared complete. Without graph visibility, the plugin API can drift into a parallel system that only happens to produce similar final logits.

## What to diff

There are three useful validation layers:

1. Tensor declaration diff.
2. Graph topology diff.
3. Numerical checkpoint/final logits diff.

Each catches different classes of mistakes.

## 1. Tensor declaration diff

Compare tensors expected by:

```text
native LLM_ARCH_TALKIE path
vs
plugin lgb_plugin_declare_model path
```

For each tensor, compare:

- name
- shape
- required/optional flag
- layer/input/output role
- op hint

Example diagnostic:

```text
BAD blocks.0.mlp.mlp_resid.weight
    native: [n_ff, n_embd], required, repeating, MUL_MAT
    plugin: [n_embd, n_ff], required, repeating, MUL_MAT
```

This diff should be deterministic and independent of runtime batch shape.

## 2. Graph topology diff

After graph construction, dump a normalized representation of `ggml_cgraph`.

Existing ggml helpers:

```c
ggml_graph_print(...)
ggml_graph_dump_dot(...)
```

DOT is useful for visualization, but too noisy for stable diffs. Add a canonical dump format for testing, such as JSON or S-expression.

## Canonical dump requirements

Each graph node should include stable fields:

```text
node id
op
name/debug label
shape
dtype
source node ids or source tensor names
view metadata where relevant
op parameters/flags where relevant
```

Exclude unstable fields:

```text
raw pointers
allocation addresses
backend buffer addresses
non-deterministic temporary IDs
```

Example JSON node:

```json
{
  "id": 42,
  "name": "Qcur",
  "layer": 0,
  "op": "MUL_MAT",
  "type": "F32",
  "shape": [5120, 1, 1, 1],
  "src": [
    { "kind": "weight", "name": "blocks.0.attn.attn_query.weight" },
    { "kind": "node", "id": 37 }
  ]
}
```

Include graph header metadata:

```json
{
  "arch": "talkie",
  "impl": "native",
  "n_tokens": 8,
  "n_outputs": 1,
  "flash_attn": false,
  "nodes": []
}
```

Runtime metadata matters because llama.cpp graph topology can depend on:

- `n_tokens`
- `n_outputs`
- batch/ubatch shape
- prefill vs decode
- KV-cache settings
- flash attention
- pooling/output mode
- LoRA/cvec enablement

## 3. Checkpoint and logits diff

Topology equality is useful, but not always required. Two graphs can be semantically equivalent with different topology.

Example: native `build_ffn(... LLM_FFN_SILU, LLM_FFN_PAR ...)` may lower to a fused or split SwiGLU form. A plugin might produce an equivalent `silu(gate) * up` decomposition.

Expose a plugin marker equivalent to native `cb(cur, name, il)`:

```c
void (*mark)(lgb_context ctx, lgb_value value, const char * name, uint32_t name_len, int32_t layer);
```

Use markers to compare intermediate tensors:

```text
inp_norm
attn_norm
Qcur
Kcur
Vcur
attn_out
attn_gain
attn_resid
ffn_norm
ffn_out
mlp_gain
mlp_resid
embed_skip
l_out
result_norm
result_output
```

Final validation should include logits comparison with a tolerance appropriate for backend/dtype.

## Strict vs semantic parity

Define test modes explicitly.

### Strict topology parity

Native and plugin graphs should have the same normalized topology.

Use this where the plugin API maps exactly to native helpers.

### Semantic parity

Native and plugin graphs may differ structurally but must match:

- tensor declarations
- selected checkpoints
- final logits
- memory/resource sanity checks

Use this when native code uses a fused helper and the plugin uses an equivalent decomposition.

## Suggested tooling

Possible future command shape:

```text
llama-graph-dump \
  --model talkie.gguf \
  --impl native \
  --prompt "hello" \
  --dump-json native.json \
  --dump-dot native.dot

llama-graph-dump \
  --model talkie.gguf \
  --impl plugin \
  --custom-arch-plugin ./talkie-builder.dll \
  --prompt "hello" \
  --dump-json plugin.json \
  --dump-dot plugin.dot

llama-graph-diff native.json plugin.json
```

For early development, internal tests or debug flags are enough. Do not block on polished CLI UX.

Initial debug flags:

```text
LLAMA_CUSTOM_ARCH_TENSOR_DUMP_JSON=/path/to/tensors.json
LLAMA_GRAPH_DUMP_JSON=/path/to/graph.json
LLAMA_GRAPH_DUMP_DOT=/path/to/graph.dot
```

The JSON graph dump is canonicalized enough for early diffs: it excludes pointers and includes node ids, names, ops, dtypes, shapes, source node ids or source tensor names, view metadata, and op parameters.

## Deliverables

- [ ] Tensor declaration dump.
- [ ] Tensor declaration diff.
- [ ] DOT graph dump for native path.
- [ ] DOT graph dump for plugin path.
- [ ] Canonical graph dump format.
- [ ] Canonical graph diff tool or test helper.
- [ ] Plugin `mark` API matching native debug callback concepts.
- [ ] Optional checkpoint comparison harness.

## Review point R3.5

Before declaring Talkie plugin parity complete, confirm:

- [ ] Native graph can be dumped.
- [ ] Plugin graph can be dumped.
- [ ] Dumps are stable enough to diff.
- [ ] Tensor declaration mismatches are easy to diagnose.
- [ ] Topology differences are meaningful, not dump noise.
- [ ] Checkpoint markers are available for native and plugin paths.
- [ ] Final logits can be compared under controlled runtime settings.

## Notes

Start with visibility over perfection. A rough JSON dump plus DOT output is enough to guide early API decisions. The canonical format can be refined as more architectures are ported.
