# Phase 1 — Native Plugin Loader Skeleton

## Goal

Add the smallest possible explicitly enabled native plugin loader and C ABI handshake.

This phase does **not** build model graphs. It only proves that llama.cpp can load a development plugin, pass a versioned API table, and call a known entry point.

## Why native plugin first?

The native plugin is an unsafe development convenience. It allows fast iteration on the handle API before choosing a sandbox backend.

The ABI must still be shaped as if it will later be called from a sandbox:

- plain C function table
- integer handles only
- no C++ ABI
- no varargs
- no raw llama.cpp/ggml pointers

## Proposed initial ABI

Create an internal header such as:

```text
src/llama-graph-builder-api.h
```

Initial contents should be minimal:

```c
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LGB_ABI_VERSION 1u

typedef uint32_t lgb_context;
typedef uint32_t lgb_tensor;
typedef uint32_t lgb_value;
typedef uint32_t lgb_shape;
typedef uint32_t lgb_f32;

typedef enum lgb_status {
    LGB_OK = 0,
    LGB_ERR_UNSUPPORTED_ABI = 1,
    LGB_ERR_INVALID_ARGUMENT = 2,
    LGB_ERR_INTERNAL = 3,
} lgb_status;

typedef enum lgb_log_level {
    LGB_LOG_DEBUG = 0,
    LGB_LOG_INFO  = 1,
    LGB_LOG_WARN  = 2,
    LGB_LOG_ERROR = 3,
} lgb_log_level;

typedef struct lgb_api {
    uint32_t abi_version;

    void (*log)(lgb_context ctx, lgb_log_level level, const char * msg, uint32_t len);
} lgb_api;

typedef int (*lgb_plugin_init_fn)(const lgb_api * api, uint32_t abi_version);
typedef int (*lgb_plugin_declare_model_fn)(lgb_context ctx);
typedef int (*lgb_plugin_build_graph_fn)(lgb_context ctx);

#ifdef __cplusplus
}
#endif
```

Phase 1 only requires `lgb_plugin_init`. The declaration/build symbols can be resolved or left for Phase 2/3, but documenting names now is useful.

## Plugin exports

A development plugin should export:

```c
extern "C" int lgb_plugin_init(const struct lgb_api * api, uint32_t abi_version);
```

Optional placeholders for later phases:

```c
extern "C" int lgb_plugin_declare_model(lgb_context ctx);
extern "C" int lgb_plugin_build_graph(lgb_context ctx);
```

For Phase 1, a dummy plugin can just check `abi_version`, call `api->log(...)`, and return `LGB_OK`.

## Native loader behavior

Implement a small loader wrapper using:

- Windows: `LoadLibraryA` / `GetProcAddress` / `FreeLibrary`
- POSIX: `dlopen` / `dlsym` / `dlclose`

Suggested internal files:

```text
src/llama-graph-builder-plugin.h
src/llama-graph-builder-plugin.cpp
```

Suggested wrapper responsibilities:

- Store the library handle.
- Resolve `lgb_plugin_init`.
- Check ABI version.
- Populate the initial `lgb_api` table.
- Call `lgb_plugin_init`.
- Report clear errors.
- Unload on destruction.

## Explicit enablement

Use an environment variable for the first skeleton to avoid touching CLI argument plumbing:

```text
LLAMA_CUSTOM_ARCH_PLUGIN=/path/to/plugin.dll
LLAMA_CUSTOM_ARCH_PLUGIN=/path/to/plugin.so
LLAMA_CUSTOM_ARCH_PLUGIN=/path/to/plugin.dylib
```

When this variable is set, log a warning similar to:

```text
native custom architecture plugin loading is enabled; this is unsafe and for development only
```

Do not load anything implicitly from a GGUF file in Phase 1.

## Where to call the loader

For the skeleton, choose the least invasive integration point:

1. Read the environment variable once during model/context initialization or a nearby internal initialization point.
2. If unset, do nothing.
3. If set, load the plugin and call `lgb_plugin_init`.

Do not wire the plugin into architecture selection yet. That belongs to later phases.

If there is uncertainty about the best long-term location, keep the loader class self-contained and add only a temporary/dev-only call site.

## Build-system notes

If adding `dlopen` on POSIX, CMake may need `${CMAKE_DL_LIBS}` linked into the `llama` target on relevant platforms.

The `llama` target is declared in:

```text
src/CMakeLists.txt
```

Add new source files there if needed.

## Minimal dummy plugin

For local testing, a tiny external plugin can be built manually outside the main target. Example shape:

```c
#include "llama-graph-builder-api.h"

static const struct lgb_api * g_api;

extern "C" int lgb_plugin_init(const struct lgb_api * api, uint32_t abi_version) {
    if (!api || abi_version != LGB_ABI_VERSION) {
        return LGB_ERR_UNSUPPORTED_ABI;
    }
    g_api = api;
    const char msg[] = "dummy graph builder plugin initialized";
    api->log(0, LGB_LOG_INFO, msg, sizeof(msg) - 1);
    return LGB_OK;
}
```

Do not commit large binary plugin artifacts.

## Expected test commands

Example manual flow:

```text
# build llama.cpp normally
cmake --build build

# build a dummy plugin separately
# see the concrete commands below

# run any simple llama.cpp command with env var set
LLAMA_CUSTOM_ARCH_PLUGIN=/absolute/path/to/dummy-plugin.so ./build/bin/llama-cli ...
```

A concrete dummy-plugin recipe for local testing:

```c++
// /tmp/lgb-dummy-plugin.cpp, or %TEMP%\lgb-dummy-plugin.cpp on Windows
#include "llama-graph-builder-api.h"

#if defined(_WIN32)
#    define LGB_EXPORT __declspec(dllexport)
#else
#    define LGB_EXPORT __attribute__((visibility("default")))
#endif

extern "C" LGB_EXPORT int lgb_plugin_init(const struct lgb_api * api, uint32_t abi_version) {
    if (!api || abi_version != LGB_ABI_VERSION || api->abi_version != LGB_ABI_VERSION) {
        return LGB_ERR_UNSUPPORTED_ABI;
    }

    const char msg[] = "dummy graph builder plugin initialized";
    api->log(0, LGB_LOG_INFO, msg, sizeof(msg) - 1);
    return LGB_OK;
}
```

```text
# Linux
c++ -std=c++17 -shared -fPIC -Isrc /tmp/lgb-dummy-plugin.cpp -o /tmp/lgb-dummy-plugin.so
LLAMA_CUSTOM_ARCH_PLUGIN=/tmp/lgb-dummy-plugin.so ./build/bin/llama-cli ...

# macOS
c++ -std=c++17 -dynamiclib -fPIC -Isrc /tmp/lgb-dummy-plugin.cpp -o /tmp/lgb-dummy-plugin.dylib
LLAMA_CUSTOM_ARCH_PLUGIN=/tmp/lgb-dummy-plugin.dylib ./build/bin/llama-cli ...

# Windows Developer PowerShell
cl /LD /EHsc /Isrc $env:TEMP\lgb-dummy-plugin.cpp /Fe:$env:TEMP\lgb-dummy-plugin.dll
$env:LLAMA_CUSTOM_ARCH_PLUGIN="$env:TEMP\lgb-dummy-plugin.dll"
.\build\bin\Release\llama-cli.exe ...
```

Success criteria:

- Without env var: behavior is unchanged.
- With valid plugin: initialization log appears.
- With missing library: clear load error.
- With missing symbol: clear symbol error.
- With ABI mismatch: clear ABI error.

## Deliverables

- [ ] `src/llama-graph-builder-api.h` or equivalent internal C ABI header.
- [ ] Native loader wrapper.
- [ ] Explicit env-var enablement.
- [ ] Warning log when native plugin loading is enabled.
- [ ] Manual dummy plugin test recipe.
- [ ] No graph-building operations yet.

## Review point R1

Before proceeding to Phase 2, confirm:

- [ ] Plugin loading is impossible unless explicitly requested.
- [ ] The ABI is plain C.
- [ ] The plugin receives no internal pointers.
- [ ] Missing library/symbol/ABI mismatch errors are clear.
- [ ] Normal runs without the env var are unchanged.
- [ ] The code is isolated enough to remove or replace later.

## Out-of-scope questions to defer

- How does the plugin declare tensors? Phase 2.
- How does the plugin build graphs? Phase 3.
- How is Talkie ported? Phase 4.
- How are native/plugin graphs diffed? Phase 3.5.
- How is GGUF metadata represented? Phase 9.
- Which sandbox backend is chosen? Phase 8+.
