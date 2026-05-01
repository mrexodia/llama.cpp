# Phase 9 — GGUF Integration

## Goal

Allow a GGUF file to carry or reference a safe custom graph-builder module once the handle API and sandbox backend are proven.

Do not start this phase until native plugin and sandbox-readiness phases are complete.

## Priority rule

Native architecture implementations remain preferred.

Recommended load order:

```text
if native llama.cpp implementation exists and is enabled:
    use native implementation
else if safe custom graph builder exists and custom builders are enabled:
    use custom builder
else:
    fail with clear unsupported architecture error
```

Unsafe native DLL/dylib plugins must remain separate from safe GGUF-contained modules.

## Potential metadata

Exact keys are future design work. A possible shape:

```text
general.architecture = "custom"
custom_graph_builder.type = "wasm" / "ebpf" / "riscv" / ...
custom_graph_builder.abi_version = 1
custom_graph_builder.entry_init = "lgb_plugin_init"
custom_graph_builder.entry_declare = "lgb_plugin_declare_model"
custom_graph_builder.entry_build = "lgb_plugin_build_graph"
custom_graph_builder.module = <bytes or tensor/blob reference>
custom_graph_builder.required_features = [...]
```

If modules are referenced externally rather than embedded, make the trust and reproducibility implications explicit.

## Feature gating

Safe custom builders should still be controlled by an explicit runtime/build setting at first.

Examples:

```text
--enable-custom-gguf-builder
```

or a build option.

Do not silently execute new module types without clear user/operator intent.

## Validation on load

Before graph building:

- check module type is supported
- check ABI version
- check required features
- check declared tensor list
- check resource limits
- check architecture/native priority behavior

During graph building:

- validate all handles and helper calls
- enforce fuel/instruction limits
- enforce graph/node limits
- reject missing outputs

After graph building:

- validate final graph outputs
- optionally dump graph for diagnostics

## Failure behavior

Failures should be clear:

```text
custom graph builder type 'x' is unsupported
custom graph builder ABI version N is unsupported
custom graph builder requires feature 'y'
custom graph builder exceeded node limit
custom graph builder did not return logits
native implementation exists; custom builder ignored
```

## Security boundary

GGUF modules must use the safe sandbox backend only.

Do not load a native DLL/dylib from GGUF automatically. Native plugin loading is a development/debug feature and should require an explicit local path provided by the user/operator.

## Deliverables

- [ ] Final GGUF metadata proposal.
- [ ] Loader support for safe custom builder module type.
- [ ] Feature gating.
- [ ] Native-priority behavior.
- [ ] Clear diagnostics.
- [ ] Tests for unsupported ABI/type/features.
- [ ] Talkie GGUF with embedded or referenced safe builder as an end-to-end test.

## Review point R9

Before treating custom GGUF builders as usable:

- [ ] Native implementation priority is unambiguous.
- [ ] Unsafe native plugin loading is not confused with safe GGUF modules.
- [ ] Unsupported runtimes fail clearly.
- [ ] Module limits are enforced.
- [ ] Model files remain inspectable/debuggable enough.
- [ ] There is an end-to-end graph dump/diff path for custom builders.

## Notes

This phase is intentionally late. Most design mistakes should be found while porting architectures through the native plugin and sandboxable handle API first.
