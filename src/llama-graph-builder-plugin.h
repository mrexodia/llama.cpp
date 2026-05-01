#pragma once

// Loads the explicitly requested development custom-architecture plugin, if any.
//
// The plugin path is read once from LLAMA_CUSTOM_ARCH_PLUGIN. If the variable is
// unset or empty, this function is a no-op and returns true. If it is set, the
// native plugin is loaded, lgb_plugin_init is called, and the library is kept
// loaded until process shutdown. Returns false when the requested plugin cannot
// be initialized.
bool llama_graph_builder_plugin_load_from_env();
