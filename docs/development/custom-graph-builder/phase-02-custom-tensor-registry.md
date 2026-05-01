# Phase 2 — Custom Tensor Registry and Declaration API

## Goal

Let a plugin declare the model tensors it expects without adding architecture-specific fields to `llama_model` or `llama_layer`.

This phase replaces hard-coded architecture tensor declarations for the plugin path with a generic registry keyed by tensor name.

## Why this phase matters

Existing native architecture loading stores tensors in named fields, for example:

```cpp
model.tok_embd
model.output
model.layers[i].wq
model.layers[i].ffn_gate
```

A custom/plugin architecture cannot add fields for every possible model. It needs a generic store:

```cpp
std::unordered_map<std::string, ggml_tensor *> custom_tensors;
```

The plugin should declare tensors during model loading, and later obtain opaque tensor handles by name during graph building.

## Scope

Implement only tensor declaration and storage for the plugin path.

Do not implement graph construction in this phase.

## Declaration phase

Add a plugin entry point:

```c
typedef int (*lgb_plugin_declare_model_fn)(lgb_context ctx);
```

Expected plugin export:

```c
extern "C" int lgb_plugin_declare_model(lgb_context ctx);
```

The host calls this after GGUF metadata/hparams are available, but before weight tensors must be created/loaded/placed.

## Declaration API sketch

Extend `lgb_api` with declaration helpers. Keep the ABI plain C and pointer+length based.

```c
typedef enum lgb_tensor_layer_role {
    LGB_TENSOR_LAYER_INPUT     = 0,
    LGB_TENSOR_LAYER_REPEATING = 1,
    LGB_TENSOR_LAYER_OUTPUT    = 2,
} lgb_tensor_layer_role;

typedef enum lgb_op_hint {
    LGB_OP_HINT_NONE     = 0,
    LGB_OP_HINT_GET_ROWS = 1,
    LGB_OP_HINT_MUL_MAT  = 2,
    LGB_OP_HINT_MUL      = 3,
    LGB_OP_HINT_ADD      = 4,
} lgb_op_hint;

typedef enum lgb_tensor_required {
    LGB_TENSOR_REQUIRED = 0,
    LGB_TENSOR_OPTIONAL = 1,
} lgb_tensor_required;

typedef struct lgb_shape_desc {
    uint32_t n_dims;
    int64_t  ne[4];
} lgb_shape_desc;

typedef struct lgb_tensor_decl {
    lgb_shape_desc        shape;
    lgb_tensor_layer_role role;
    lgb_op_hint           op_hint;
    lgb_tensor_required   required;
} lgb_tensor_decl;

int (*declare_tensor)(
    lgb_context ctx,
    const char * name,
    uint32_t name_len,
    const lgb_tensor_decl * decl);
```

String formatting should remain host-side and fixed-arity:

```c
int (*declare_tensor_0)(lgb_context ctx, const char * name, uint32_t name_len, const lgb_tensor_decl * decl);
int (*declare_tensor_1)(lgb_context ctx, const char * pattern, uint32_t pattern_len, uint32_t i, const lgb_tensor_decl * decl);
int (*declare_tensor_2)(lgb_context ctx, const char * pattern, uint32_t pattern_len, uint32_t i, uint32_t j, const lgb_tensor_decl * decl);
```

`declare_tensor_0` may just call `declare_tensor` internally.

## Hparam access

Do not expose `llama_hparams *`.

Expose normalized integer and scalar accessors:

```c
typedef enum lgb_hparam_key {
    LGB_HPARAM_N_LAYER = 0,
    LGB_HPARAM_N_EMBD,
    LGB_HPARAM_N_VOCAB,
    LGB_HPARAM_N_FF,
    LGB_HPARAM_N_HEAD,
    LGB_HPARAM_N_HEAD_KV,
    LGB_HPARAM_N_EMBD_HEAD_K,
    LGB_HPARAM_N_EMBD_HEAD_V,
    LGB_HPARAM_N_ROT,
    LGB_HPARAM_N_CTX_ORIG,
    LGB_HPARAM_NORM_RMS_EPS,
} lgb_hparam_key;

uint32_t (*hparam_u32)(lgb_context ctx, lgb_hparam_key key, uint32_t layer, uint32_t default_value);
lgb_f32  (*hparam_f32)(lgb_context ctx, lgb_hparam_key key, uint32_t layer, lgb_f32 default_value);
```

Use `layer` for per-layer values when applicable. Use `UINT32_MAX` or `0` consistently for global values; document the convention chosen in the header.

## Talkie declaration target

The Talkie plugin declaration should be able to describe:

```text
embed.weight
lm_head
lm_head_gain.w_g

blocks.%u.attn.attn_query.weight
blocks.%u.attn.attn_key.weight
blocks.%u.attn.attn_value.weight
blocks.%u.attn.attn_resid.weight
blocks.%u.attn.head_gain.head_g
blocks.%u.attn_gain.a_g

blocks.%u.mlp.mlp_gate.weight
blocks.%u.mlp.mlp_linear.weight
blocks.%u.mlp.mlp_resid.weight
blocks.%u.mlp_gain.a_g
blocks.%u.embed_skip.a_g
```

Expected shapes:

```text
embed.weight                         [n_embd, n_vocab]
lm_head                              [n_embd, n_vocab]
lm_head_gain.w_g                     [1]

blocks.%u.attn.attn_query.weight     [n_embd, n_embd]
blocks.%u.attn.attn_key.weight       [n_embd, n_embd]
blocks.%u.attn.attn_value.weight     [n_embd, n_embd]
blocks.%u.attn.attn_resid.weight     [n_embd, n_embd]
blocks.%u.attn.head_gain.head_g      [n_head]
blocks.%u.attn_gain.a_g              [1]

blocks.%u.mlp.mlp_gate.weight        [n_embd, n_ff]
blocks.%u.mlp.mlp_linear.weight      [n_embd, n_ff]
blocks.%u.mlp.mlp_resid.weight       [n_ff, n_embd]
blocks.%u.mlp_gain.a_g               [1]
blocks.%u.embed_skip.a_g             [1]
```

## Host implementation notes

Create a host-side declaration context that stores:

- declared name
- expected shape
- required/optional flag
- layer role
- op hint
- created `ggml_tensor *` after model tensor creation

The generic registry must be accessible later by graph-building code.

## Tensor placement hints

Use existing llama.cpp tensor placement concepts where possible.

The declaration should provide enough information to approximate `LLM_TENSOR_INFOS` behavior:

- input tensors usually map to input/host placement
- repeating layer tensors map to repeating/layer placement
- output tensors map to output placement
- op hints help backend buffer assignment

Do not try to solve all placement details in Phase 2. Capture the data needed to improve it later.

## Implementation notes

When the declaration API is added to `lgb_api`, bump `LGB_ABI_VERSION` so older Phase 1-only binaries fail the handshake clearly instead of seeing a shorter API table. The native loader may treat `lgb_plugin_declare_model` as optional so Phase 1 smoke plugins can still be useful when rebuilt against the current header.

The first host implementation stores declarations in `llama_model::custom_tensors`. If a declared tensor was already created by the native architecture path, the registry points at that tensor after validating the declared shape. If it was not created natively, the host creates it from the declaration before `done_getting_tensors()` so extra GGUF tensors can be accounted for without architecture-specific fields.

## Deliverables

- [ ] Plugin `lgb_plugin_declare_model` symbol resolved and called.
- [ ] Declaration API in `lgb_api`.
- [ ] Hparam accessor API sufficient for Talkie.
- [ ] Generic custom tensor registry.
- [ ] Host creates/loads declared tensors.
- [ ] Talkie tensor declarations can be expressed by a dummy plugin.
- [ ] No graph construction yet.

## Review point R2

Before proceeding to graph construction, confirm:

- [ ] Declared tensors are created with correct names and shapes.
- [ ] Required/optional behavior is clear.
- [ ] Tensor placement hints are not worse than necessary for a prototype.
- [ ] No Talkie-specific fields were added for the plugin path.
- [ ] Hparam access does not expose internal pointers.
- [ ] The declaration phase happens early enough in model loading.

## Deferred questions

- Exact graph helper set: Phase 3.
- Native/plugin tensor declaration diff tooling: Phase 3.5.
- How to represent unusual tensor naming beyond two indices: Phase 7 if needed.
- GGUF storage of plugin modules: Phase 9.
