# Phase 5 — Error Model, Diagnostics, and Limits

## Goal

Make the development plugin path robust enough to iterate on without crashing llama.cpp for ordinary plugin mistakes.

Native DLL/dylib plugins are inherently unsafe at the OS level, but the handle API should still catch API misuse cleanly.

## Error model

Use a consistent status model across callbacks.

Suggested status values:

```c
typedef enum lgb_status {
    LGB_OK = 0,
    LGB_ERR_UNSUPPORTED_ABI = 1,
    LGB_ERR_INVALID_ARGUMENT = 2,
    LGB_ERR_INVALID_CONTEXT = 3,
    LGB_ERR_INVALID_HANDLE = 4,
    LGB_ERR_MISSING_TENSOR = 5,
    LGB_ERR_SHAPE_MISMATCH = 6,
    LGB_ERR_UNSUPPORTED_OP = 7,
    LGB_ERR_LIMIT_EXCEEDED = 8,
    LGB_ERR_INTERNAL = 9,
} lgb_status;
```

For callbacks that return handles, reserve handle `0` as invalid if practical. Then callbacks can return `0` and set context error details.

## Error details

The host should keep a per-context error string/record.

Possible API:

```c
void (*set_error)(lgb_context ctx, const char * msg, uint32_t len);
int  (*has_error)(lgb_context ctx);
```

Host callbacks should set structured errors themselves. Plugin-provided errors are helpful for plugin-level validation, but host validation errors should not depend on the plugin doing the right thing.

## Diagnostics to prioritize

Make these clear:

- missing plugin library
- missing plugin symbol
- ABI mismatch
- declaration attempted in build phase
- graph op attempted in declaration phase
- invalid context handle
- invalid tensor/value handle
- missing declared tensor
- tensor exists but has unexpected shape
- unsupported hparam key
- unsupported op for current runtime mode
- missing `return_logits` or required output
- graph/node limit exceeded

## Limits

Even before sandboxing, define limits as part of the API contract.

Initial examples:

```text
max declared tensors
max graph values/handles
max graph nodes
max tensor name length
max pattern length
max error string length
max layer count accepted by plugin API
max dimensions per shape
```

These limits prevent accidental runaway behavior and map naturally to future sandbox fuel/memory limits.

## Handle validation rules

Every callback should validate:

- context is live
- current phase allows this call
- each handle exists
- handle kind is correct (`tensor` vs `value` vs `shape`)
- handle belongs to this context
- handle has not been invalidated
- tensor/value shape is compatible with the requested op

Do not trust plugin-provided handles.

## Phase separation checks

The same API table may be visible during declaration and graph building, but calls should be phase-checked.

Examples:

```text
declare_tensor during build_graph -> error
linear during declare_model -> error
return_logits during declare_model -> error
```

## Initial enforced limits

The prototype ABI currently exposes these constants in `llama-graph-builder-api.h`:

```c
#define LGB_LIMIT_MAX_TENSOR_NAME 4096u
#define LGB_LIMIT_MAX_PATTERN_LEN 4096u
#define LGB_LIMIT_MAX_LOG_LEN     (64u*1024u)
```

Handle `0` is invalid for tensor and value handles. Host callbacks set a per-context error string and handle-returning callbacks return `0` on failure.

## Bad-plugin tests

Add small tests or manual test plugins for:

1. ABI mismatch.
2. Missing `lgb_plugin_init`.
3. `lgb_plugin_init` returns error.
4. Invalid tensor handle passed to `linear`.
5. Invalid value handle passed to `add`.
6. Missing required tensor.
7. Shape mismatch.
8. No logits returned.
9. Too many graph nodes/values.
10. Overlong tensor name/pattern.

## Logging

Keep logging explicit and controlled.

A plugin should be able to log through:

```c
void (*log)(lgb_context ctx, lgb_log_level level, const char * msg, uint32_t len);
```

Do not let the future sandbox depend on libc `printf`.

## Deliverables

- [ ] Consistent `lgb_status` values.
- [ ] Per-context error detail storage.
- [ ] Host-side validation for all existing callbacks.
- [ ] Phase checks.
- [ ] Initial API limits.
- [ ] Bad-plugin tests or manual test recipes.
- [ ] Clear logs for load/init/declaration/build failures.

## Review point R5

Before expanding beyond Talkie, confirm:

- [ ] A buggy plugin can fail without crashing llama.cpp through ordinary API misuse.
- [ ] Error messages identify the failing callback and reason.
- [ ] Limits are explicit and documented.
- [ ] The error model is compatible with a future sandbox.
- [ ] Native no-plugin runs are unaffected.

## Notes

This phase does not make native plugins safe. A native plugin can still crash or compromise the process. The goal is API robustness and future sandbox readiness, not OS-level isolation.
