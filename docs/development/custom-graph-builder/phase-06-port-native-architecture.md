# Phase 6 — Port One Normal Native Architecture Through the API

## Goal

Verify that the handle API is not Talkie-specific by expressing a normal llama.cpp architecture through it.

Recommended first target: a LLaMA-like dense decoder.

## Why LLaMA-like first?

A LLaMA-like model exercises common patterns that Talkie does not fully cover:

- weighted RMSNorm
- standard RoPE rather than `rope_ext_back`
- GQA/MQA shapes
- standard tensor names
- output norm tensor
- common FFN layout

It is also an easy baseline for comparing native and handle-built graphs.

## Scope

This phase is still experimental. The goal is not to replace native LLaMA. The goal is to validate the API shape.

Native architecture implementations must remain preferred.

## Likely new API helpers

### Weighted RMSNorm

Talkie uses weightless RMSNorm. Most architectures use norm weights:

```c
lgb_value (*rms_norm_w)(lgb_context ctx, lgb_value x, lgb_tensor weight, lgb_f32 eps);
```

Possibly also bias-capable norm for later:

```c
lgb_value (*norm_wb)(lgb_context ctx, lgb_value x, lgb_tensor weight, lgb_tensor bias, lgb_f32 eps);
```

### Optional tensors

Some architectures support optional biases or optional output tensors:

```c
lgb_tensor (*tensor_optional_0)(...);
lgb_tensor (*tensor_optional_1)(...);
int        (*tensor_is_valid)(lgb_context ctx, lgb_tensor tensor);
```

### Standard RoPE

```c
lgb_value (*rope_ext)(lgb_context ctx, lgb_value x, lgb_value pos, uint32_t n_rot);
```

or a more general descriptor-based helper if needed.

### More shape/view helpers

LLaMA-like models may need helpers beyond `reshape_3d`:

```c
reshape_2d
reshape_4d
view_2d
view_3d
permute
cont
```

Add only what the port needs.

## Initial implemented helpers

The first expansion adds the generic helpers needed by a dense decoder port:

```c
lgb_value (*rms_norm_w)(lgb_context ctx, lgb_value x, lgb_tensor weight, lgb_f32 eps);
lgb_tensor (*tensor_optional_0)(lgb_context ctx, const char * name, uint32_t name_len);
lgb_tensor (*tensor_optional_1)(lgb_context ctx, const char * pattern, uint32_t pattern_len, uint32_t i);
int        (*tensor_is_valid)(lgb_context ctx, lgb_tensor tensor);
lgb_value (*rope_ext)(lgb_context ctx, lgb_value x, lgb_value pos, uint32_t n_rot);
```

A first dense LLaMA-like example plugin lives at:

```text
examples/custom-graph-builder/llama-dense-plugin/llama_dense_plugin.cpp
```

It intentionally targets the simplest dense decoder path and documents unsupported variants in its README.

## Validation

Use the Phase 3.5 dump/diff tools:

1. Native tensor declaration vs handle declaration.
2. Native graph vs handle graph.
3. Intermediate checkpoint comparisons.
4. Final logits comparison.

Use CPU first and fixed runtime settings.

## Deliverables

- [ ] A LLaMA-like builder implemented through the handle API.
- [ ] Any new generic helpers required by the port.
- [ ] Declaration diff passes or differences are documented.
- [ ] Graph topology diff is identical or explainably different.
- [ ] Final logits match within tolerance.
- [ ] API gaps are documented.

## Review point R6

Before expanding by architecture family, confirm:

- [ ] The API feels like a plausible replacement surface for `llm_graph_context`-style builders.
- [ ] Helpers added for the LLaMA-like port are generic.
- [ ] Plugin/handle source remains close to native model builder style.
- [ ] No raw internals leaked across the boundary.
- [ ] Native implementation priority is preserved.

## Deferred questions

- MoE routing: Phase 7B.
- Encoder and bidirectional attention: Phase 7C.
- Cross-attention: Phase 7D.
- Recurrent/SSM state: Phase 7E.
