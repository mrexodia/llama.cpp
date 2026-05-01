#pragma once

#include "llama-graph-builder-api.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct ggml_tensor;

struct llama_graph_builder_tensor_decl {
    std::string name;
    lgb_tensor_decl decl = {};
    int32_t layer = -1;
    ggml_tensor * tensor = nullptr;
};

struct llama_graph_builder_registry {
    bool add_tensor(
            const std::string & name,
            const lgb_tensor_decl & decl,
            int32_t layer,
            std::string & error);

    llama_graph_builder_tensor_decl * find(const std::string & name);
    const llama_graph_builder_tensor_decl * find(const std::string & name) const;

    bool empty() const;
    size_t size() const;

    std::string dump_json() const;

    std::vector<llama_graph_builder_tensor_decl> tensors;

private:
    std::unordered_map<std::string, size_t> by_name;
};
