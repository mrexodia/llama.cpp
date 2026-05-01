#pragma once

struct llama_model;
struct llm_graph_context;

// Loads the explicitly requested development custom-architecture plugin, if any.
//
// The plugin path is read once from LLAMA_CUSTOM_ARCH_PLUGIN. If the variable is
// unset or empty, this function is a no-op and returns true. If it is set, the
// native plugin is loaded, lgb_plugin_init is called, and the library is kept
// loaded until process shutdown. Returns false when the requested plugin cannot
// be initialized.
bool llama_graph_builder_plugin_load_from_env();

// Runs the optional model declaration phase for the loaded plugin.
//
// If no plugin is loaded or the plugin does not export lgb_plugin_declare_model,
// this function is a no-op and returns true. On success, declared tensors are
// stored on model.custom_tensors.
bool llama_graph_builder_plugin_declare_model(llama_model & model);

// Returns true when an explicitly loaded plugin exports lgb_plugin_build_graph
// and graph building has been explicitly enabled for development.
bool llama_graph_builder_plugin_build_graph_enabled();

// Runs the plugin graph-building phase against a host-owned graph context.
bool llama_graph_builder_plugin_build_graph(const llama_model & model, llm_graph_context & graph);
