# Phase 3 — Minimal Handle-Based Graph API

## Goal

Implement the smallest graph-building API needed to express Talkie through opaque handles.

The plugin should construct a ggml graph through host callbacks. The plugin still must not see `ggml_tensor *`, `ggml_context *`, `llama_model *`, raw tensor memory, or backend internals.

## Scope

Target only Talkie-level graph construction.

Do not attempt to support all llama.cpp architectures in this phase.

## Host-side concept

The host owns tables such as:

```cpp
std::vector<ggml_tensor *> value_handles;
std::vector<ggml_tensor *> tensor_handles;
```

The plugin receives only `uint32_t` handles.

Every API callback validates:

- context handle
- input handles
- tensor existence
- basic shape compatibility
- graph/node limits
- required runtime state availability

## Build entry point

Use the plugin export:

```c
extern "C" int lgb_plugin_build_graph(lgb_context ctx);
```

The host calls this from a custom graph builder path analogous to native `llm_build_*` classes.

## Minimal API for Talkie

### Tensor lookup

```c
lgb_tensor (*tensor_0)(lgb_context ctx, const char * name, uint32_t name_len);
lgb_tensor (*tensor_1)(lgb_context ctx, const char * pattern, uint32_t pattern_len, uint32_t i);
lgb_tensor (*tensor_2)(lgb_context ctx, const char * pattern, uint32_t pattern_len, uint32_t i, uint32_t j);
lgb_value  (*tensor_value)(lgb_context ctx, lgb_tensor tensor);
```

`tensor_1` and `tensor_2` are fixed-format helpers for `%u`-style indices. Avoid general varargs/`printf` in the plugin ABI.

`tensor_value` converts a tensor handle into a value handle for scalar/gain tensors that participate directly in elementwise graph ops.

### Inputs

```c
lgb_value (*input_embedding)(lgb_context ctx, lgb_tensor tok_embd);
lgb_value (*input_pos)(lgb_context ctx);
lgb_value (*input_out_ids)(lgb_context ctx);
```

`input_embedding` should mirror `llm_graph_context::build_inp_embd` behavior, including token vs embedding input selection and LoRA behavior where applicable.

### Basic graph ops

```c
lgb_value (*linear)(lgb_context ctx, lgb_tensor weight, lgb_value x);
lgb_value (*rms_norm)(lgb_context ctx, lgb_value x, lgb_f32 eps);
lgb_value (*reshape_3d)(lgb_context ctx, lgb_value x, int64_t ne0, int64_t ne1, int64_t ne2);
lgb_value (*cast_f32)(lgb_context ctx, lgb_value x);
lgb_value (*add)(lgb_context ctx, lgb_value a, lgb_value b);
lgb_value (*mul)(lgb_context ctx, lgb_value a, lgb_value b);
lgb_value (*silu)(lgb_context ctx, lgb_value x);
lgb_value (*get_rows)(lgb_context ctx, lgb_value x, lgb_value rows);
```

`linear` should initially lower through the same path as `build_lora_mm` if possible, so LoRA behavior does not diverge unnecessarily.

### RoPE

Talkie needs `ggml_rope_ext_back` behavior:

```c
lgb_value (*rope_ext_back)(lgb_context ctx, lgb_value x, lgb_value pos, uint32_t n_rot);
```

This host helper should use the current graph context's rope parameters:

- rope type
- original context length
- frequency base/scale
- extension factor
- attention factor
- beta fast/slow

Do not make the plugin compute or own those details in Phase 3.

### KV-cache attention intrinsic

Expose KV-cache attention as a host intrinsic:

```c
lgb_value (*self_attn_kv)(
    lgb_context ctx,
    uint32_t layer,
    lgb_value q,
    lgb_value k,
    lgb_value v,
    lgb_tensor wo,
    lgb_f32 scale);
```

This should mirror the native `build_attn(inp_attn, wo, ..., q, k, v, ..., scale, il)` path and let the host manage:

- KV cache writes
- attention masks
- flash attention selection
- unified KV behavior
- graph ordering/scheduling details

### Optional cvec hook

Talkie native code calls `build_cvec(cur, il)`. Add a helper if needed:

```c
lgb_value (*apply_cvec)(lgb_context ctx, lgb_value x, uint32_t layer);
```

If not implemented initially, document the limitation and avoid enabling cvec in parity tests.

### Outputs

```c
void (*return_embd)(lgb_context ctx, lgb_value x);
void (*return_logits)(lgb_context ctx, lgb_value x);
```

The host maps these to `res->t_embd` and `res->t_logits`.

## Scalar representation

Avoid ABI-level `float` if possible.

Recommended initial representation:

```c
typedef uint32_t lgb_f32; // IEEE-754 f32 bits
```

Required scalar helpers:

```c
lgb_f32 (*f32_from_bits)(uint32_t bits);
lgb_f32 (*hparam_f32)(lgb_context ctx, lgb_hparam_key key, uint32_t layer, lgb_f32 default_value);
lgb_f32 (*f32_rsqrt_u32)(lgb_context ctx, uint32_t x);
```

Talkie needs:

- RMS epsilon, default `1e-5f`
- attention scale `1.0f / sqrtf(n_embd_head)`

Both can be represented without VM-side floating point.

## Talkie graph outline

The plugin should be able to express:

```text
x = rms_norm(input_embedding(embed.weight))
e0 = x
pos = input_pos()
out_ids = input_out_ids()

for il in layers:
    a = rms_norm(x)
    q = reshape_3d(linear(q_w, a), head_dim, n_head, n_tokens)
    k = reshape_3d(linear(k_w, a), head_dim, n_head, n_tokens)
    v = reshape_3d(linear(v_w, a), head_dim, n_head, n_tokens)
    q = rope_ext_back(q, pos, n_rot)
    k = rope_ext_back(k, pos, n_rot)
    q = rms_norm(q)
    k = rms_norm(k)
    q = mul(q, reshape_3d(cast_f32(head_gain), 1, n_head, 1))
    attn = self_attn_kv(il, q, k, v, wo, scale)

    residual = x
    e = e0
    if final layer:
        attn = get_rows(attn, out_ids)
        residual = get_rows(residual, out_ids)
        e = get_rows(e, out_ids)

    x = add(residual, mul(attn, attn_gain))
    ffn_in = x
    m = rms_norm(ffn_in)
    m = linear(down, mul(silu(linear(gate, m)), linear(up, m)))
    x = add(ffn_in, mul(m, mlp_gain))
    x = add(x, mul(e, embed_skip))
    x = apply_cvec(x, il)

embd = rms_norm(x)
logits = mul(linear(lm_head, embd), lm_head_gain)
return_embd(embd)
return_logits(logits)
```

## Explicit graph-build enablement

The native architecture builder remains the default even when a plugin is loaded. For the development plugin graph path, require an additional explicit opt-in:

```text
LLAMA_CUSTOM_ARCH_PLUGIN_BUILD=1
```

This bypasses the native graph builder for the loaded model and is unsafe development-only behavior.

## Deliverables

- [ ] Host graph-builder context with handle tables.
- [ ] Plugin `lgb_plugin_build_graph` is called from a custom builder path.
- [ ] Minimal Talkie graph op callbacks are implemented.
- [ ] Handle validation exists for every callback.
- [ ] Outputs are returned through handles.
- [ ] A dummy plugin can build a trivial graph or fail cleanly.

## Review point R3

Before Talkie parity work, confirm:

- [ ] Invalid handles fail cleanly.
- [ ] `linear` preserves LoRA behavior where practical.
- [ ] `self_attn_kv` preserves llama.cpp KV-cache behavior.
- [ ] The plugin does not own masks, KV cache, backend buffers, or tensor memory.
- [ ] The API still looks sandboxable.
- [ ] Missing helpers are listed instead of worked around unsafely.

## Deferred questions

- Graph dump/diff tooling: Phase 3.5.
- Full Talkie parity: Phase 4.
- Rich error model and limits: Phase 5.
- Weighted norms, fused QKV, MoE, encoder paths: Phase 6+.
