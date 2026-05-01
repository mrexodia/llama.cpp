# Phase 0 — Scope Lock and Architecture Notes

## Goal

Lock the initial scope before coding. This phase prevents the prototype from expanding into a full custom architecture system before the central graph-builder API is proven.

Phase 0 is primarily a review/documentation gate. The first implementation phase is Phase 1.

## Core decision

Build only this first:

```text
explicit native DLL/dylib plugin
        ↓
plain C handle-based graph-builder ABI
        ↓
host-owned llama.cpp/ggml objects
```

Defer these until later:

- sandbox backend selection
- GGUF-embedded modules
- WASM/eBPF/RISC-V interpreter work
- full custom architecture productization
- support for every llama.cpp model family

## Initial non-goals

Do not implement these in Phase 0 or Phase 1:

- No embedded GGUF module.
- No WASM/eBPF/RISC-V runtime.
- No claim that native plugin loading is safe.
- No tokenizer customization.
- No dynamic C/C++ compilation.
- No public stable API promise.
- No graph op surface beyond the minimal Phase 1 handshake.
- No changes to existing native architecture priority.

## Invariants

1. Existing native llama.cpp architectures take priority.
2. Native plugin loading must be explicit and visibly unsafe.
3. No raw `ggml_tensor *`, `ggml_context *`, `llama_model *`, tensor data pointer, backend pointer, or KV-cache pointer crosses the boundary.
4. The ABI is plain C.
5. All plugin-visible references are integer handles.
6. The API should be compatible with a future baremetal/sandbox target.
7. The prototype should make it easy to diff native and plugin behavior.

## Terminology

- **Host**: llama.cpp process and C++ implementation that owns real state.
- **Plugin**: initial native DLL/dylib loaded explicitly for development.
- **Sandbox backend**: future WASM/eBPF/RISC-V/etc. interpreter that will call the same conceptual ABI.
- **Handle**: `uint32_t` identifier referring to a host-owned object.
- **Declaration phase**: plugin declares tensors and metadata needed for model loading.
- **Build phase**: plugin constructs a ggml graph through handle API calls.

## Initial source layout suggestion

Exact file names can change, but keep the prototype isolated. Suggested names:

```text
src/llama-graph-builder-api.h       # plain C ABI types and function table
src/llama-graph-builder-plugin.h    # C++ loader/internal wrapper
src/llama-graph-builder-plugin.cpp  # native DLL/dylib loading
```

Phase 1 can start with only the API header and native loader.

## Deliverables

- This scope document.
- Agreement that Phase 1 only implements a native plugin loader skeleton and ABI handshake.
- Agreement that unsafe native plugin loading is not the final safe GGUF design.

## Review point R0

Before coding Phase 1, confirm:

- [ ] The prototype scope is intentionally limited.
- [ ] The first code change does not add graph ops.
- [ ] The first code change does not add GGUF metadata.
- [ ] The first code change does not add a sandbox runtime.
- [ ] Native plugin loading is clearly marked unsafe and opt-in.
- [ ] The planned ABI does not expose internal pointers.

## Notes for implementers

If a design question arises during Phase 1 that requires tensor declaration, graph building, model loading integration, or sandbox behavior, record it as a Phase 2+ question instead of solving it immediately.
