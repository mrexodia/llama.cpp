#pragma once

#include <string>

struct ggml_cgraph;
struct llm_graph_params;

std::string llama_graph_dump_json(const ggml_cgraph * gf, const llm_graph_params & params, const char * impl);

void llama_graph_dump_json_to_file(const ggml_cgraph * gf, const llm_graph_params & params, const char * impl, const char * path);
void llama_graph_dump_dot_to_file(const ggml_cgraph * gf, const char * path);
