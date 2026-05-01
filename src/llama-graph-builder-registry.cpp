#include "llama-graph-builder-registry.h"

bool llama_graph_builder_registry::add_tensor(
        const std::string & name,
        const lgb_tensor_decl & decl,
        int32_t layer,
        std::string & error) {
    if (name.empty()) {
        error = "tensor name is empty";
        return false;
    }
    if (decl.shape.n_dims == 0 || decl.shape.n_dims > 4) {
        error = "tensor '" + name + "' has invalid dimension count " + std::to_string(decl.shape.n_dims);
        return false;
    }
    for (uint32_t i = 0; i < decl.shape.n_dims; ++i) {
        if (decl.shape.ne[i] <= 0) {
            error = "tensor '" + name + "' has non-positive dimension " + std::to_string(i);
            return false;
        }
    }
    for (uint32_t i = decl.shape.n_dims; i < 4; ++i) {
        if (decl.shape.ne[i] != 0 && decl.shape.ne[i] != 1) {
            error = "tensor '" + name + "' has unused dimension " + std::to_string(i) + " set to " + std::to_string(decl.shape.ne[i]);
            return false;
        }
    }
    if (decl.role != LGB_TENSOR_LAYER_INPUT &&
            decl.role != LGB_TENSOR_LAYER_REPEATING &&
            decl.role != LGB_TENSOR_LAYER_OUTPUT) {
        error = "tensor '" + name + "' has invalid layer role " + std::to_string((int) decl.role);
        return false;
    }
    if (decl.op_hint != LGB_OP_HINT_NONE &&
            decl.op_hint != LGB_OP_HINT_GET_ROWS &&
            decl.op_hint != LGB_OP_HINT_MUL_MAT &&
            decl.op_hint != LGB_OP_HINT_MUL &&
            decl.op_hint != LGB_OP_HINT_ADD) {
        error = "tensor '" + name + "' has invalid op hint " + std::to_string((int) decl.op_hint);
        return false;
    }
    if (decl.required != LGB_TENSOR_REQUIRED && decl.required != LGB_TENSOR_OPTIONAL) {
        error = "tensor '" + name + "' has invalid required flag " + std::to_string((int) decl.required);
        return false;
    }
    if (decl.role == LGB_TENSOR_LAYER_REPEATING && layer < 0) {
        error = "repeating tensor '" + name + "' was declared without a layer index";
        return false;
    }
    if (decl.role != LGB_TENSOR_LAYER_REPEATING && layer >= 0) {
        error = "non-repeating tensor '" + name + "' was declared with a layer index";
        return false;
    }

    auto it = by_name.find(name);
    if (it != by_name.end()) {
        const auto & prev = tensors[it->second];
        if (prev.layer != layer ||
                prev.decl.shape.n_dims != decl.shape.n_dims ||
                prev.decl.role != decl.role ||
                prev.decl.op_hint != decl.op_hint ||
                prev.decl.required != decl.required) {
            error = "conflicting declaration for tensor '" + name + "'";
            return false;
        }
        for (uint32_t i = 0; i < decl.shape.n_dims; ++i) {
            if (prev.decl.shape.ne[i] != decl.shape.ne[i]) {
                error = "conflicting declaration for tensor '" + name + "'";
                return false;
            }
        }
        return true;
    }

    by_name.emplace(name, tensors.size());
    tensors.push_back({ name, decl, layer, nullptr });
    return true;
}

llama_graph_builder_tensor_decl * llama_graph_builder_registry::find(const std::string & name) {
    auto it = by_name.find(name);
    return it == by_name.end() ? nullptr : &tensors[it->second];
}

const llama_graph_builder_tensor_decl * llama_graph_builder_registry::find(const std::string & name) const {
    auto it = by_name.find(name);
    return it == by_name.end() ? nullptr : &tensors[it->second];
}

bool llama_graph_builder_registry::empty() const {
    return tensors.empty();
}

size_t llama_graph_builder_registry::size() const {
    return tensors.size();
}
