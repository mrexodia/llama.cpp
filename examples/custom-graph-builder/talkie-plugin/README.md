# Talkie custom graph-builder plugin

Experimental native plugin that mirrors the native Talkie graph builder through the handle-based `lgb_api`.

Build with the normal CMake tree, then run with explicit development opt-ins:

```text
LLAMA_CUSTOM_ARCH_PLUGIN=/absolute/path/to/lgb-talkie-plugin.dll \
LLAMA_CUSTOM_ARCH_PLUGIN_BUILD=1 \
LLAMA_GRAPH_DUMP_JSON=plugin-graph.json \
./llama-cli -m talkie.gguf -p "hello"
```

Use without `LLAMA_CUSTOM_ARCH_PLUGIN_BUILD=1` to exercise only the init/declaration path while preserving the native graph builder.

Native plugin loading is unsafe and for local development only.
