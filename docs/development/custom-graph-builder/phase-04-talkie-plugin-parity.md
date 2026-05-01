# Phase 4 — Talkie Plugin Parity

## Goal

Port the current native Talkie graph builder to a plugin that uses only the handle-based API, then compare it against the native implementation.

Talkie is the first proving ground because it is close to a standard decoder-only transformer while still exercising custom architecture behavior.

## Native reference files

Study these before porting:

```text
src/models/talkie.cpp
src/models/models.h
src/llama-model.cpp       # LLM_ARCH_TALKIE hparams, tensor creation, dispatch
src/llama-model.h         # Talkie-specific fields in llama_model/llama_layer
src/llama-arch.cpp        # Talkie tensor names and tensor info
src/llama-arch.h
```

## Talkie concepts that must map to the API

- token embedding via `embed.weight`
- weightless RMSNorm
- separate Q/K/V projections
- `ggml_rope_ext_back` for Q/K
- Q/K RMSNorm after RoPE
- per-head Q gain
- KV-cache self attention
- attention scalar gain
- parallel SwiGLU FFN
- MLP scalar gain
- per-layer embedding skip from the initial normalized embedding
- final-layer `out_ids` gathering
- final RMSNorm
- output projection via `lm_head`
- output scalar gain via `lm_head_gain.w_g`
- optional cvec behavior if supported

## Expected plugin layout

The plugin should have two main exports:

```c
extern "C" int lgb_plugin_declare_model(lgb_context ctx);
extern "C" int lgb_plugin_build_graph(lgb_context ctx);
```

A local source file might be organized as:

```text
examples/custom-graph-builder/talkie-plugin/talkie_plugin.c
```

or another experimental location. Avoid committing binary artifacts.

The initial example lives at:

```text
examples/custom-graph-builder/talkie-plugin/talkie_plugin.cpp
```

It is built as a native module named `lgb-talkie-plugin` and must still be explicitly enabled with both `LLAMA_CUSTOM_ARCH_PLUGIN` and `LLAMA_CUSTOM_ARCH_PLUGIN_BUILD=1` for graph-building tests.

## Declaration outline

```c
int lgb_plugin_declare_model(lgb_context ctx) {
    uint32_t L = api->hparam_u32(ctx, LGB_HPARAM_N_LAYER, ...);
    uint32_t E = api->hparam_u32(ctx, LGB_HPARAM_N_EMBD, ...);
    uint32_t V = api->hparam_u32(ctx, LGB_HPARAM_N_VOCAB, ...);
    uint32_t F = api->hparam_u32(ctx, LGB_HPARAM_N_FF, ...);
    uint32_t H = api->hparam_u32(ctx, LGB_HPARAM_N_HEAD, ...);

    declare embed.weight;
    declare lm_head;
    declare lm_head_gain.w_g;

    for each layer:
        declare q/k/v/o weights;
        declare attention gain tensors;
        declare MLP weights;
        declare MLP and embedding skip gains;

    return LGB_OK;
}
```

## Build outline

```c
int lgb_plugin_build_graph(lgb_context ctx) {
    uint32_t L = ...;
    uint32_t H = ...;
    uint32_t D = ...;
    uint32_t R = ...;
    lgb_f32 eps = ...;
    lgb_f32 scale = api->f32_rsqrt_u32(ctx, D);

    lgb_value x = api->input_embedding(ctx, api->tensor_0(ctx, "embed.weight", ...));
    x = api->rms_norm(ctx, x, eps);
    api->mark(ctx, x, "inp_norm", ..., -1);

    lgb_value e0 = x;
    lgb_value pos = api->input_pos(ctx);
    lgb_value out_ids = api->input_out_ids(ctx);

    for (uint32_t il = 0; il < L; ++il) {
        ... attention ...
        ... final-layer get_rows ...
        ... FFN ...
        ... embedding skip ...
        ... apply_cvec if available ...
    }

    lgb_value embd = api->rms_norm(ctx, x, eps);
    api->return_embd(ctx, embd);

    lgb_value logits = api->linear(ctx, api->tensor_0(ctx, "lm_head", ...), embd);
    logits = api->mul(ctx, logits, api->cast_f32(ctx, api->tensor_0(ctx, "lm_head_gain.w_g", ...)));
    api->return_logits(ctx, logits);

    return LGB_OK;
}
```

## Parity strategy

Use four validation levels:

1. Tensor declaration diff passes.
2. Canonical graph topology diff is identical or explainably different.
3. Named intermediate checkpoints match numerically.
4. Final logits match numerically.

Use CPU backend first. Disable optional features not yet supported by the API, such as cvec or LoRA, unless the relevant helpers are already implemented.

## Runtime settings for comparison

Record the exact settings used for parity tests:

- model file
- prompt/tokens
- `n_tokens`
- `n_outputs`
- batch/ubatch layout
- prefill vs decode
- KV-cache settings
- flash attention on/off
- cvec/LoRA state
- backend
- dtype/quantization

Graph topology may legitimately change with these settings.

## Deliverables

- [ ] Talkie plugin declaration implementation.
- [ ] Talkie plugin graph implementation.
- [ ] Native-vs-plugin tensor declaration diff.
- [ ] Native-vs-plugin graph dump/diff.
- [ ] Checkpoint comparison for key markers.
- [ ] Final logits comparison.
- [ ] List of any intentional topology differences.
- [ ] List of missing API helpers discovered during porting.

## Review point R4

Before moving to robustness work, confirm:

- [ ] The plugin source is recognizably close to `src/models/talkie.cpp`.
- [ ] No raw internals leaked into the plugin API.
- [ ] Differences from native Talkie are documented.
- [ ] Output matches native Talkie under controlled settings.
- [ ] Any new API helper added for Talkie is generic enough to keep.
- [ ] The path does not regress native Talkie behavior.

## Common pitfalls

- Forgetting final-layer `out_ids` gathering for `cur`, `residual`, and `e0`.
- Using standard RoPE instead of `rope_ext_back`.
- Forgetting Q/K RMSNorm after RoPE.
- Applying per-head gain with the wrong shape.
- Reversing MLP weight shapes.
- Comparing graphs with different runtime settings.
