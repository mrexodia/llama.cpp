# Custom Architecture Graph Builder Plan

This directory contains the staged plan for an experimental handle-based graph-building API for custom llama.cpp model architectures.

The current goal is intentionally narrow:

> Build a handle-based graph-builder API and prove it first through an explicitly loaded native DLL/dylib plugin. Defer all sandbox, GGUF embedding, and VM decisions until the API itself works.

This is **not** a complete upstream proposal yet. It is a prototype plan intended to keep development reviewable and to prevent the plugin path from drifting away from llama.cpp's native model builders.

## Core idea

A custom architecture builder should be able to construct a ggml graph in a style close to existing `src/models/*.cpp` code, but without receiving direct access to llama.cpp or ggml internals.

The plugin/sandbox code sees opaque handles only:

```c
typedef uint32_t lgb_context;
typedef uint32_t lgb_tensor;
typedef uint32_t lgb_value;
typedef uint32_t lgb_shape;
typedef uint32_t lgb_f32;
```

The host owns the real objects:

- `ggml_context *`
- `ggml_tensor *`
- `llama_model *`
- KV cache / recurrent state / backend state
- tensor memory

The first implementation may load a native DLL/dylib for convenience, but the API should already be shaped like a future sandbox import table.

## Design invariants

1. Native llama.cpp architecture implementations remain preferred.
2. Native plugin loading is explicit and unsafe; it is for development only.
3. No raw ggml/llama pointers cross the API boundary.
4. The exported ABI is plain C, not C++.
5. The API avoids varargs, `printf`, STL, exceptions, and raw allocation requirements.
6. Float values are represented as `lgb_f32` bits or scalar handles; the future VM should not need native floating-point arithmetic.
7. Model declaration and graph construction are separate phases.
8. Validation includes tensor declaration diffs, graph topology dumps/diffs, checkpoint comparisons, and final logits checks.

## Phase index

| Phase | File | Purpose |
| --- | --- | --- |
| 0 | [phase-00-scope.md](phase-00-scope.md) | Scope lock, invariants, non-goals |
| 1 | [phase-01-native-plugin-loader.md](phase-01-native-plugin-loader.md) | Explicit native DLL/dylib loader skeleton |
| 2 | [phase-02-custom-tensor-registry.md](phase-02-custom-tensor-registry.md) | Plugin-driven tensor declaration and generic custom tensor storage |
| 3 | [phase-03-minimal-graph-api.md](phase-03-minimal-graph-api.md) | Minimal handle graph API sufficient for Talkie |
| 3.5 | [phase-03-5-graph-dump-diff.md](phase-03-5-graph-dump-diff.md) | Native/plugin graph visibility and diffing |
| 4 | [phase-04-talkie-plugin-parity.md](phase-04-talkie-plugin-parity.md) | Port Talkie builder to plugin and compare with native implementation |
| 5 | [phase-05-errors-diagnostics-limits.md](phase-05-errors-diagnostics-limits.md) | Error model, diagnostics, limits, bad-plugin behavior |
| 6 | [phase-06-port-native-architecture.md](phase-06-port-native-architecture.md) | Port a normal native architecture through the handle API |
| 7 | [phase-07-architecture-family-expansion.md](phase-07-architecture-family-expansion.md) | Expand by model family: transformer variants, MoE, encoder, recurrent/SSM |
| 8 | [phase-08-sandbox-readiness.md](phase-08-sandbox-readiness.md) | Freeze a sandboxable ABI subset |
| 9 | [phase-09-gguf-integration.md](phase-09-gguf-integration.md) | Embed/reference safe custom builders from GGUF |

## Starting point for a new implementer

Read these in order:

1. This file.
2. [phase-00-scope.md](phase-00-scope.md).
3. [phase-01-native-plugin-loader.md](phase-01-native-plugin-loader.md).

Then implement Phase 1 only.

Do **not** start by adding graph ops, tensor declaration, GGUF metadata, WASM, eBPF, or RISC-V. Phase 1 is only the native plugin loader skeleton and a minimal C ABI handshake.

## Key code references

Talkie implementation currently lives in:

- `src/models/talkie.cpp`
- `src/models/models.h`
- `src/llama-model.cpp` (`LLM_ARCH_TALKIE` hparams, tensor loading, builder dispatch)
- `src/llama-model.h` (Talkie-specific tensor fields)
- `src/llama-arch.cpp` / `src/llama-arch.h` (Talkie tensor names and tensor info)

Graph-building helpers to study:

- `src/llama-graph.h`
- `src/llama-graph.cpp`
- `ggml/include/ggml.h`

Existing graph dump hooks:

- `ggml_graph_print`
- `ggml_graph_dump_dot`

## Review cadence

Each phase has a review checklist. Do not proceed to the next phase until the current phase's review point is satisfied.

The recurring review questions are:

1. Is the API still sandboxable later?
2. Did any raw internal pointer cross the boundary?
3. Can a buggy plugin fail cleanly?
4. Is the plugin source close to existing llama.cpp model code?
5. Is each new helper generic, or only solving Talkie?
6. Does the native implementation still take priority?
7. Does the path preserve llama.cpp runtime behavior: KV cache, LoRA, cvec, batching, output IDs?
8. Can the same builder source plausibly compile to a baremetal/sandbox target later?
