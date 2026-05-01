# Dense LLaMA-like custom graph-builder plugin

Experimental Phase 6 plugin for a simple dense decoder-only LLaMA-like graph. It intentionally does not cover MoE, fused QKV, LoRA-specific scale tensors, Llama 3 rope factors, or architecture-specific variants.

Use it only for controlled API-shape experiments with `LLAMA_CUSTOM_ARCH_PLUGIN_BUILD=1`.
