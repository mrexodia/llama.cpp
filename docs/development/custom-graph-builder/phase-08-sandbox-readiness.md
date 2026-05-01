# Phase 8 — Sandbox Readiness

## Goal

Freeze a subset of the handle API that can be implemented by a future safe interpreter backend such as WASM, eBPF, RISC-V, or a custom baremetal-C target.

This phase happens only after the native plugin path proves that the API can build real graphs.

## Key idea

The native plugin API is a development vehicle. The eventual safe backend should call the same conceptual graph-builder ABI, but without native code execution.

The sandboxed builder still only builds graphs. It must not execute inference or access raw tensor data.

## Sandbox ABI requirements

The sandboxable subset should have:

- plain C-like ABI
- `uint32_t` handles
- pointer+length strings
- no varargs
- no C++ ABI
- no STL/exceptions/RTTI dependency
- no host pointers
- no tensor data access
- no filesystem/network/clock/random/env access
- no raw allocation assumptions
- deterministic helper behavior
- explicit limits
- instruction/fuel metering in the sandbox backend

## Floating point

The builder should not require VM-side floating point.

Use:

```c
typedef uint32_t lgb_f32;
```

where `lgb_f32` is either:

1. IEEE-754 f32 bits, or
2. an opaque host scalar handle.

If using bits, host callbacks validate values before use.

Required scalar helpers should cover common graph-builder needs:

```c
lgb_f32 f32_from_bits(uint32_t bits);
lgb_f32 hparam_f32(...);
lgb_f32 f32_rsqrt_u32(...);
lgb_f32 f32_div_u32(...);
lgb_f32 f32_mul(...);
lgb_f32 f32_add(...);
int     f32_gt(...);
```

Do not require the sandbox VM to implement tensor math or general floating-point math.

## String and name handling

Avoid sandbox-side formatting.

Prefer fixed-arity host helpers:

```c
tensor_0(name)
tensor_1(pattern, i)
tensor_2(pattern, i, j)
```

If more patterns are required later, add fixed helpers or static string tables rather than varargs.

## Limits to freeze

Document and enforce:

- max instructions/fuel
- max stack/linear memory for sandbox
- max declared tensors
- max graph values
- max graph nodes
- max string length
- max pattern length
- max error length
- max dimensions
- max layer/expert counts accepted by helpers

## Host imports

The sandbox should only import graph-builder helpers. No WASI, libc syscalls, or arbitrary host callbacks.

All useful work should happen through opaque-handle helpers:

```text
hparam access
tensor lookup/declaration
shape/scalar construction
graph ops
runtime intrinsics
return outputs
logging/error reporting
```

## Deliverables

- [ ] Sandbox ABI subset header.
- [ ] List of allowed imports/helpers.
- [ ] List of forbidden capabilities.
- [ ] Limits/fuel model.
- [ ] Talkie builder source compiles for the sandbox target.
- [ ] Sandbox backend calls the same host implementation used by native plugin callbacks.
- [ ] Native plugin-only helpers are either removed or marked non-sandboxable.

## Review point R8

Before GGUF integration, confirm:

- [ ] The same builder source can plausibly target native plugin and sandbox.
- [ ] No helper requires raw pointers or unrestricted memory.
- [ ] No helper requires VM-side floating point.
- [ ] All imports are deterministic and bounded.
- [ ] The sandbox cannot access tensor data directly.
- [ ] The sandbox output is a host-built ggml graph through validated helpers.

## Notes

This phase chooses or validates a sandbox backend, but the earlier phases should not depend on which backend wins. The API shape should be the stable part.
