#include "llama-graph-builder-plugin.h"

#include "llama-graph-builder-api.h"
#include "llama-graph-builder-registry.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <dlfcn.h>
#endif

namespace {

constexpr const char * LGB_PLUGIN_ENV_VAR = "LLAMA_CUSTOM_ARCH_PLUGIN";
constexpr const char * LGB_PLUGIN_INIT_SYMBOL = "lgb_plugin_init";
constexpr const char * LGB_PLUGIN_DECLARE_MODEL_SYMBOL = "lgb_plugin_declare_model";
constexpr const char * LGB_PLUGIN_BUILD_GRAPH_SYMBOL = "lgb_plugin_build_graph";
constexpr const char * LGB_PLUGIN_BUILD_GRAPH_ENV_VAR = "LLAMA_CUSTOM_ARCH_PLUGIN_BUILD";
constexpr uint32_t LGB_PLUGIN_LOG_MAX_LEN = LGB_LIMIT_MAX_LOG_LEN;
constexpr uint32_t LGB_PLUGIN_MAX_NAME_LEN = LGB_LIMIT_MAX_TENSOR_NAME;
constexpr uint32_t LGB_PLUGIN_MAX_PATTERN_LEN = LGB_LIMIT_MAX_PATTERN_LEN;

const char * lgb_status_name(int status) {
    switch (status) {
        case LGB_OK:                      return "LGB_OK";
        case LGB_ERR_UNSUPPORTED_ABI:     return "LGB_ERR_UNSUPPORTED_ABI";
        case LGB_ERR_INVALID_ARGUMENT:    return "LGB_ERR_INVALID_ARGUMENT";
        case LGB_ERR_INVALID_CONTEXT:     return "LGB_ERR_INVALID_CONTEXT";
        case LGB_ERR_INVALID_HANDLE:      return "LGB_ERR_INVALID_HANDLE";
        case LGB_ERR_MISSING_TENSOR:      return "LGB_ERR_MISSING_TENSOR";
        case LGB_ERR_SHAPE_MISMATCH:      return "LGB_ERR_SHAPE_MISMATCH";
        case LGB_ERR_UNSUPPORTED_OP:      return "LGB_ERR_UNSUPPORTED_OP";
        case LGB_ERR_LIMIT_EXCEEDED:      return "LGB_ERR_LIMIT_EXCEEDED";
        case LGB_ERR_INTERNAL:            return "LGB_ERR_INTERNAL";
        default:                          return "unknown status";
    }
}

ggml_log_level lgb_to_ggml_log_level(lgb_log_level level) {
    switch (level) {
        case LGB_LOG_DEBUG: return GGML_LOG_LEVEL_DEBUG;
        case LGB_LOG_INFO:  return GGML_LOG_LEVEL_INFO;
        case LGB_LOG_WARN:  return GGML_LOG_LEVEL_WARN;
        case LGB_LOG_ERROR: return GGML_LOG_LEVEL_ERROR;
    }

    return GGML_LOG_LEVEL_ERROR;
}

void lgb_host_log(lgb_context ctx, lgb_log_level level, const char * msg, uint32_t len) {
    if (msg == nullptr && len != 0) {
        LLAMA_LOG_ERROR("lgb plugin: ignoring null log message with len = %u\n", (unsigned) len);
        return;
    }

    const uint32_t len_log = len > LGB_PLUGIN_LOG_MAX_LEN ? LGB_PLUGIN_LOG_MAX_LEN : len;
    const bool has_newline = len_log > 0 && msg[len_log - 1] == '\n';
    const char * text = msg != nullptr ? msg : "";

    if (ctx != 0) {
        llama_log_internal(lgb_to_ggml_log_level(level),
                "lgb plugin(ctx=%u): %.*s%s",
                (unsigned) ctx, (int) len_log, text, has_newline ? "" : "\n");
    } else {
        llama_log_internal(lgb_to_ggml_log_level(level),
                "lgb plugin: %.*s%s",
                (int) len_log, text, has_newline ? "" : "\n");
    }

    if (len_log != len) {
        LLAMA_LOG_WARN("lgb plugin: log message truncated from %u bytes\n", (unsigned) len);
    }
}

uint32_t lgb_f32_from_float(float value) {
    uint32_t bits;
    static_assert(sizeof(bits) == sizeof(value), "unexpected float size");
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

enum class lgb_host_phase {
    declare,
    build,
};

struct lgb_host_context {
    lgb_host_phase phase = lgb_host_phase::declare;
    const llama_model * model = nullptr;
    llama_graph_builder_registry * registry = nullptr;
    llm_graph_context * graph = nullptr;
    llm_graph_input_attn_kv * inp_attn_kv = nullptr;
    std::vector<ggml_tensor *> tensor_handles;
    std::vector<ggml_tensor *> value_handles;
    std::string error;
};

std::mutex & lgb_context_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::unordered_map<lgb_context, std::unique_ptr<lgb_host_context>> & lgb_contexts() {
    static std::unordered_map<lgb_context, std::unique_ptr<lgb_host_context>> contexts;
    return contexts;
}

lgb_context & lgb_next_context_id() {
    static lgb_context next = 1;
    return next;
}

lgb_host_context * lgb_get_context_locked(lgb_context ctx) {
    auto & contexts = lgb_contexts();
    auto it = contexts.find(ctx);
    return it == contexts.end() ? nullptr : it->second.get();
}

void lgb_set_error_locked(lgb_host_context & hctx, const std::string & error) {
    if (hctx.error.empty()) {
        hctx.error = error;
    }
}

void lgb_set_error(lgb_context ctx, const char * msg, uint32_t len) {
    if (msg == nullptr && len != 0) {
        return;
    }
    if (len > LGB_PLUGIN_MAX_NAME_LEN) {
        len = LGB_PLUGIN_MAX_NAME_LEN;
    }

    const std::string text = msg ? std::string(msg, msg + len) : std::string();

    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    if (auto * hctx = lgb_get_context_locked(ctx)) {
        lgb_set_error_locked(*hctx, text);
    }
}

int lgb_has_error(lgb_context ctx) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    if (auto * hctx = lgb_get_context_locked(ctx)) {
        return !hctx->error.empty();
    }
    return 1;
}

lgb_context lgb_context_create_id_locked() {
    lgb_context id = lgb_next_context_id();
    if (id == 0) {
        id = ++lgb_next_context_id();
    }
    lgb_next_context_id() = id + 1;
    return id;
}

lgb_context lgb_context_create(llama_model & model, llama_graph_builder_registry & registry) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());

    lgb_context id = lgb_context_create_id_locked();
    std::unique_ptr<lgb_host_context> hctx(new lgb_host_context());
    hctx->phase = lgb_host_phase::declare;
    hctx->model = &model;
    hctx->registry = &registry;
    lgb_contexts().emplace(id, std::move(hctx));
    return id;
}

lgb_context lgb_context_create(const llama_model & model, llm_graph_context & graph) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());

    lgb_context id = lgb_context_create_id_locked();
    std::unique_ptr<lgb_host_context> hctx(new lgb_host_context());
    hctx->phase = lgb_host_phase::build;
    hctx->model = &model;
    hctx->registry = model.custom_tensors.get();
    hctx->graph = &graph;
    hctx->tensor_handles.push_back(nullptr);
    hctx->value_handles.push_back(nullptr);
    lgb_contexts().emplace(id, std::move(hctx));
    return id;
}

std::string lgb_context_destroy(lgb_context ctx) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());

    auto & contexts = lgb_contexts();
    auto it = contexts.find(ctx);
    if (it == contexts.end()) {
        return "invalid graph builder context " + std::to_string((unsigned) ctx);
    }

    std::string error = it->second->error;
    contexts.erase(it);
    return error;
}

bool lgb_format_pattern(const char * pattern, uint32_t pattern_len, const std::vector<uint32_t> & args, std::string & out, std::string & error) {
    if (pattern == nullptr) {
        error = "pattern is null";
        return false;
    }
    if (pattern_len > LGB_PLUGIN_MAX_PATTERN_LEN) {
        error = "pattern is too long";
        return false;
    }

    out.clear();
    out.reserve(pattern_len + args.size()*8);

    size_t arg_index = 0;
    for (uint32_t i = 0; i < pattern_len; ++i) {
        const char c = pattern[i];
        if (c != '%') {
            out.push_back(c);
            continue;
        }

        if (i + 1 >= pattern_len) {
            error = "pattern ends with '%'";
            return false;
        }

        const char next = pattern[++i];
        if (next == '%') {
            out.push_back('%');
            continue;
        }
        if (next != 'u') {
            error = "pattern contains unsupported format '%" + std::string(1, next) + "'";
            return false;
        }
        if (arg_index >= args.size()) {
            error = "pattern contains too many '%u' placeholders";
            return false;
        }
        out += std::to_string(args[arg_index++]);
    }

    if (arg_index != args.size()) {
        error = "pattern contains too few '%u' placeholders";
        return false;
    }
    return true;
}

int lgb_declare_tensor_impl(lgb_context ctx, const char * name, uint32_t name_len, const lgb_tensor_decl * decl, int32_t layer) {
    if (decl == nullptr) {
        return LGB_ERR_INVALID_ARGUMENT;
    }
    if (name == nullptr) {
        return LGB_ERR_INVALID_ARGUMENT;
    }
    if (name_len == 0) {
        return LGB_ERR_INVALID_ARGUMENT;
    }
    if (name_len > LGB_PLUGIN_MAX_NAME_LEN) {
        return LGB_ERR_LIMIT_EXCEEDED;
    }

    std::string name_str(name, name + name_len);
    std::lock_guard<std::mutex> lock(lgb_context_mutex());

    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || hctx->registry == nullptr) {
        return LGB_ERR_INVALID_CONTEXT;
    }
    if (hctx->phase != lgb_host_phase::declare) {
        lgb_set_error_locked(*hctx, "declare_tensor called outside declaration phase");
        return LGB_ERR_INVALID_CONTEXT;
    }

    std::string error;
    if (!hctx->registry->add_tensor(name_str, *decl, layer, error)) {
        lgb_set_error_locked(*hctx, "declare_tensor('" + name_str + "'): " + error);
        return LGB_ERR_INVALID_ARGUMENT;
    }

    return LGB_OK;
}

int lgb_declare_tensor(lgb_context ctx, const char * name, uint32_t name_len, const lgb_tensor_decl * decl) {
    return lgb_declare_tensor_impl(ctx, name, name_len, decl, -1);
}

int lgb_declare_tensor_0(lgb_context ctx, const char * name, uint32_t name_len, const lgb_tensor_decl * decl) {
    return lgb_declare_tensor_impl(ctx, name, name_len, decl, -1);
}

int lgb_declare_tensor_1(lgb_context ctx, const char * pattern, uint32_t pattern_len, uint32_t i, const lgb_tensor_decl * decl) {
    std::string name;
    std::string error;
    if (!lgb_format_pattern(pattern, pattern_len, { i }, name, error)) {
        std::lock_guard<std::mutex> lock(lgb_context_mutex());
        if (auto * hctx = lgb_get_context_locked(ctx)) {
            lgb_set_error_locked(*hctx, "declare_tensor_1: " + error);
        }
        return LGB_ERR_INVALID_ARGUMENT;
    }
    const int32_t layer = decl != nullptr && decl->role == LGB_TENSOR_LAYER_REPEATING ? (int32_t) i : -1;
    return lgb_declare_tensor_impl(ctx, name.data(), (uint32_t) name.size(), decl, layer);
}

int lgb_declare_tensor_2(lgb_context ctx, const char * pattern, uint32_t pattern_len, uint32_t i, uint32_t j, const lgb_tensor_decl * decl) {
    std::string name;
    std::string error;
    if (!lgb_format_pattern(pattern, pattern_len, { i, j }, name, error)) {
        std::lock_guard<std::mutex> lock(lgb_context_mutex());
        if (auto * hctx = lgb_get_context_locked(ctx)) {
            lgb_set_error_locked(*hctx, "declare_tensor_2: " + error);
        }
        return LGB_ERR_INVALID_ARGUMENT;
    }
    const int32_t layer = decl != nullptr && decl->role == LGB_TENSOR_LAYER_REPEATING ? (int32_t) i : -1;
    return lgb_declare_tensor_impl(ctx, name.data(), (uint32_t) name.size(), decl, layer);
}

uint32_t lgb_normalize_layer(lgb_host_context & hctx, uint32_t layer) {
    if (layer == LGB_HPARAM_LAYER_GLOBAL) {
        return 0;
    }
    if (hctx.model == nullptr || layer >= hctx.model->hparams.n_layer) {
        lgb_set_error_locked(hctx, "hparam layer index out of range: " + std::to_string(layer));
        return 0;
    }
    return layer;
}

uint32_t lgb_hparam_u32(lgb_context ctx, lgb_hparam_key key, uint32_t layer, uint32_t default_value) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());

    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || hctx->model == nullptr) {
        return default_value;
    }

    const llama_model & model = *hctx->model;
    const llama_hparams & hparams = model.hparams;
    const uint32_t il = lgb_normalize_layer(*hctx, layer);

    switch (key) {
        case LGB_HPARAM_N_LAYER:       return hparams.n_layer;
        case LGB_HPARAM_N_EMBD:        return hparams.n_embd;
        case LGB_HPARAM_N_VOCAB:       return (uint32_t) model.vocab.n_tokens();
        case LGB_HPARAM_N_FF:          return hparams.n_ff(il);
        case LGB_HPARAM_N_HEAD:        return hparams.n_head(il);
        case LGB_HPARAM_N_HEAD_KV:     return hparams.n_head_kv(il);
        case LGB_HPARAM_N_EMBD_HEAD_K: return hparams.n_embd_head_k(il);
        case LGB_HPARAM_N_EMBD_HEAD_V: return hparams.n_embd_head_v(il);
        case LGB_HPARAM_N_ROT:         return hparams.n_rot(il);
        case LGB_HPARAM_N_CTX_ORIG:    return hparams.n_ctx_train;
        case LGB_HPARAM_NORM_RMS_EPS:
            lgb_set_error_locked(*hctx, "hparam_u32 called with f32 key LGB_HPARAM_NORM_RMS_EPS");
            return default_value;
    }

    lgb_set_error_locked(*hctx, "unsupported hparam_u32 key " + std::to_string((int) key));
    return default_value;
}

lgb_f32 lgb_hparam_f32(lgb_context ctx, lgb_hparam_key key, uint32_t layer, lgb_f32 default_value) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());

    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || hctx->model == nullptr) {
        return default_value;
    }

    const llama_hparams & hparams = hctx->model->hparams;
    (void) lgb_normalize_layer(*hctx, layer);

    switch (key) {
        case LGB_HPARAM_NORM_RMS_EPS:
            return lgb_f32_from_float(hparams.f_norm_rms_eps);
        case LGB_HPARAM_N_LAYER:
        case LGB_HPARAM_N_EMBD:
        case LGB_HPARAM_N_VOCAB:
        case LGB_HPARAM_N_FF:
        case LGB_HPARAM_N_HEAD:
        case LGB_HPARAM_N_HEAD_KV:
        case LGB_HPARAM_N_EMBD_HEAD_K:
        case LGB_HPARAM_N_EMBD_HEAD_V:
        case LGB_HPARAM_N_ROT:
        case LGB_HPARAM_N_CTX_ORIG:
            lgb_set_error_locked(*hctx, "hparam_f32 called with integer key " + std::to_string((int) key));
            return default_value;
    }

    lgb_set_error_locked(*hctx, "unsupported hparam_f32 key " + std::to_string((int) key));
    return default_value;
}

float lgb_f32_to_float(lgb_f32 value) {
    float result;
    static_assert(sizeof(result) == sizeof(value), "unexpected float size");
    memcpy(&result, &value, sizeof(result));
    return result;
}

bool lgb_is_build_context_locked(lgb_host_context & hctx, const char * fn) {
    if (hctx.phase != lgb_host_phase::build || hctx.graph == nullptr) {
        lgb_set_error_locked(hctx, std::string(fn) + " called outside graph build phase");
        return false;
    }
    return true;
}

ggml_tensor * lgb_get_tensor_handle_locked(lgb_host_context & hctx, lgb_tensor handle, const char * fn) {
    if (handle == 0 || handle >= hctx.tensor_handles.size() || hctx.tensor_handles[handle] == nullptr) {
        lgb_set_error_locked(hctx, std::string(fn) + " received invalid tensor handle " + std::to_string(handle));
        return nullptr;
    }
    return hctx.tensor_handles[handle];
}

ggml_tensor * lgb_get_value_handle_locked(lgb_host_context & hctx, lgb_value handle, const char * fn) {
    if (handle == 0 || handle >= hctx.value_handles.size() || hctx.value_handles[handle] == nullptr) {
        lgb_set_error_locked(hctx, std::string(fn) + " received invalid value handle " + std::to_string(handle));
        return nullptr;
    }
    return hctx.value_handles[handle];
}

lgb_tensor lgb_add_tensor_handle_locked(lgb_host_context & hctx, ggml_tensor * tensor) {
    if (tensor == nullptr) {
        return 0;
    }
    if (hctx.tensor_handles.size() >= UINT32_MAX) {
        lgb_set_error_locked(hctx, "tensor handle limit exceeded");
        return 0;
    }
    hctx.tensor_handles.push_back(tensor);
    return (lgb_tensor) (hctx.tensor_handles.size() - 1);
}

lgb_value lgb_add_value_handle_locked(lgb_host_context & hctx, ggml_tensor * value) {
    if (value == nullptr) {
        return 0;
    }
    if (hctx.value_handles.size() >= UINT32_MAX) {
        lgb_set_error_locked(hctx, "value handle limit exceeded");
        return 0;
    }
    hctx.value_handles.push_back(value);
    return (lgb_value) (hctx.value_handles.size() - 1);
}

lgb_tensor lgb_tensor_by_name(lgb_context ctx, const std::string & name, bool required) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());

    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || hctx->model == nullptr || !lgb_is_build_context_locked(*hctx, "tensor lookup")) {
        return 0;
    }

    ggml_tensor * tensor = nullptr;
    if (hctx->registry) {
        if (auto * decl = hctx->registry->find(name)) {
            tensor = decl->tensor;
        }
    }
    if (tensor == nullptr) {
        tensor = const_cast<ggml_tensor *>(hctx->model->get_tensor(name.c_str()));
    }
    if (tensor == nullptr) {
        if (required) {
            lgb_set_error_locked(*hctx, "missing tensor '" + name + "'");
        }
        return 0;
    }

    return lgb_add_tensor_handle_locked(*hctx, tensor);
}

lgb_tensor lgb_tensor_0(lgb_context ctx, const char * name, uint32_t name_len) {
    if (name == nullptr || name_len == 0 || name_len > LGB_PLUGIN_MAX_NAME_LEN) {
        return 0;
    }
    return lgb_tensor_by_name(ctx, std::string(name, name + name_len), true);
}

lgb_tensor lgb_tensor_1(lgb_context ctx, const char * pattern, uint32_t pattern_len, uint32_t i) {
    std::string name;
    std::string error;
    if (!lgb_format_pattern(pattern, pattern_len, { i }, name, error)) {
        std::lock_guard<std::mutex> lock(lgb_context_mutex());
        if (auto * hctx = lgb_get_context_locked(ctx)) {
            lgb_set_error_locked(*hctx, "tensor_1: " + error);
        }
        return 0;
    }
    return lgb_tensor_by_name(ctx, name, true);
}

lgb_tensor lgb_tensor_2(lgb_context ctx, const char * pattern, uint32_t pattern_len, uint32_t i, uint32_t j) {
    std::string name;
    std::string error;
    if (!lgb_format_pattern(pattern, pattern_len, { i, j }, name, error)) {
        std::lock_guard<std::mutex> lock(lgb_context_mutex());
        if (auto * hctx = lgb_get_context_locked(ctx)) {
            lgb_set_error_locked(*hctx, "tensor_2: " + error);
        }
        return 0;
    }
    return lgb_tensor_by_name(ctx, name, true);
}

lgb_tensor lgb_tensor_optional_0(lgb_context ctx, const char * name, uint32_t name_len) {
    if (name == nullptr || name_len == 0 || name_len > LGB_PLUGIN_MAX_NAME_LEN) {
        return 0;
    }
    return lgb_tensor_by_name(ctx, std::string(name, name + name_len), false);
}

lgb_tensor lgb_tensor_optional_1(lgb_context ctx, const char * pattern, uint32_t pattern_len, uint32_t i) {
    std::string name;
    std::string error;
    if (!lgb_format_pattern(pattern, pattern_len, { i }, name, error)) {
        return 0;
    }
    return lgb_tensor_by_name(ctx, name, false);
}

int lgb_tensor_is_valid(lgb_context ctx, lgb_tensor tensor_handle) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    return hctx != nullptr && tensor_handle != 0 && tensor_handle < hctx->tensor_handles.size() && hctx->tensor_handles[tensor_handle] != nullptr;
}

lgb_value lgb_tensor_value(lgb_context ctx, lgb_tensor tensor_handle) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "tensor_value")) {
        return 0;
    }
    ggml_tensor * tensor = lgb_get_tensor_handle_locked(*hctx, tensor_handle, "tensor_value");
    return lgb_add_value_handle_locked(*hctx, tensor);
}

lgb_value lgb_input_embedding(lgb_context ctx, lgb_tensor tok_embd_handle) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "input_embedding")) {
        return 0;
    }
    ggml_tensor * tok_embd = lgb_get_tensor_handle_locked(*hctx, tok_embd_handle, "input_embedding");
    if (tok_embd == nullptr) {
        return 0;
    }
    return lgb_add_value_handle_locked(*hctx, hctx->graph->build_inp_embd(tok_embd));
}

lgb_value lgb_input_pos(lgb_context ctx) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "input_pos")) {
        return 0;
    }
    return lgb_add_value_handle_locked(*hctx, hctx->graph->build_inp_pos());
}

lgb_value lgb_input_out_ids(lgb_context ctx) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "input_out_ids")) {
        return 0;
    }
    ggml_tensor * out_ids = hctx->graph->build_inp_out_ids();
    if (out_ids == nullptr) {
        lgb_set_error_locked(*hctx, "input_out_ids is unavailable for this graph");
        return 0;
    }
    return lgb_add_value_handle_locked(*hctx, out_ids);
}

lgb_value lgb_linear(lgb_context ctx, lgb_tensor weight_handle, lgb_value x_handle) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "linear")) {
        return 0;
    }
    ggml_tensor * weight = lgb_get_tensor_handle_locked(*hctx, weight_handle, "linear");
    ggml_tensor * x = lgb_get_value_handle_locked(*hctx, x_handle, "linear");
    if (weight == nullptr || x == nullptr) {
        return 0;
    }
    return lgb_add_value_handle_locked(*hctx, hctx->graph->build_lora_mm(weight, x));
}

lgb_value lgb_rms_norm(lgb_context ctx, lgb_value x_handle, lgb_f32 eps) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "rms_norm")) {
        return 0;
    }
    ggml_tensor * x = lgb_get_value_handle_locked(*hctx, x_handle, "rms_norm");
    if (x == nullptr) {
        return 0;
    }
    return lgb_add_value_handle_locked(*hctx, ggml_rms_norm(hctx->graph->ctx0, x, lgb_f32_to_float(eps)));
}

lgb_value lgb_rms_norm_w(lgb_context ctx, lgb_value x_handle, lgb_tensor weight_handle, lgb_f32 eps) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "rms_norm_w")) {
        return 0;
    }
    ggml_tensor * x = lgb_get_value_handle_locked(*hctx, x_handle, "rms_norm_w");
    ggml_tensor * weight = lgb_get_tensor_handle_locked(*hctx, weight_handle, "rms_norm_w");
    if (x == nullptr || weight == nullptr) {
        return 0;
    }
    ggml_tensor * cur = ggml_rms_norm(hctx->graph->ctx0, x, lgb_f32_to_float(eps));
    cur = ggml_mul(hctx->graph->ctx0, cur, weight);
    return lgb_add_value_handle_locked(*hctx, cur);
}

lgb_value lgb_reshape_3d(lgb_context ctx, lgb_value x_handle, int64_t ne0, int64_t ne1, int64_t ne2) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "reshape_3d")) {
        return 0;
    }
    ggml_tensor * x = lgb_get_value_handle_locked(*hctx, x_handle, "reshape_3d");
    if (x == nullptr) {
        return 0;
    }
    return lgb_add_value_handle_locked(*hctx, ggml_reshape_3d(hctx->graph->ctx0, x, ne0, ne1, ne2));
}

lgb_value lgb_cast_f32(lgb_context ctx, lgb_value x_handle) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "cast_f32")) {
        return 0;
    }
    ggml_tensor * x = lgb_get_value_handle_locked(*hctx, x_handle, "cast_f32");
    if (x == nullptr) {
        return 0;
    }
    return lgb_add_value_handle_locked(*hctx, ggml_cast(hctx->graph->ctx0, x, GGML_TYPE_F32));
}

lgb_value lgb_add(lgb_context ctx, lgb_value a_handle, lgb_value b_handle) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "add")) {
        return 0;
    }
    ggml_tensor * a = lgb_get_value_handle_locked(*hctx, a_handle, "add");
    ggml_tensor * b = lgb_get_value_handle_locked(*hctx, b_handle, "add");
    if (a == nullptr || b == nullptr) {
        return 0;
    }
    return lgb_add_value_handle_locked(*hctx, ggml_add(hctx->graph->ctx0, a, b));
}

lgb_value lgb_mul(lgb_context ctx, lgb_value a_handle, lgb_value b_handle) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "mul")) {
        return 0;
    }
    ggml_tensor * a = lgb_get_value_handle_locked(*hctx, a_handle, "mul");
    ggml_tensor * b = lgb_get_value_handle_locked(*hctx, b_handle, "mul");
    if (a == nullptr || b == nullptr) {
        return 0;
    }
    return lgb_add_value_handle_locked(*hctx, ggml_mul(hctx->graph->ctx0, a, b));
}

lgb_value lgb_silu(lgb_context ctx, lgb_value x_handle) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "silu")) {
        return 0;
    }
    ggml_tensor * x = lgb_get_value_handle_locked(*hctx, x_handle, "silu");
    if (x == nullptr) {
        return 0;
    }
    return lgb_add_value_handle_locked(*hctx, ggml_silu(hctx->graph->ctx0, x));
}

lgb_value lgb_get_rows(lgb_context ctx, lgb_value x_handle, lgb_value rows_handle) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "get_rows")) {
        return 0;
    }
    ggml_tensor * x = lgb_get_value_handle_locked(*hctx, x_handle, "get_rows");
    ggml_tensor * rows = lgb_get_value_handle_locked(*hctx, rows_handle, "get_rows");
    if (x == nullptr || rows == nullptr) {
        return 0;
    }
    return lgb_add_value_handle_locked(*hctx, ggml_get_rows(hctx->graph->ctx0, x, rows));
}

lgb_value lgb_rope_ext(lgb_context ctx, lgb_value x_handle, lgb_value pos_handle, uint32_t n_rot) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "rope_ext")) {
        return 0;
    }
    ggml_tensor * x = lgb_get_value_handle_locked(*hctx, x_handle, "rope_ext");
    ggml_tensor * pos = lgb_get_value_handle_locked(*hctx, pos_handle, "rope_ext");
    if (x == nullptr || pos == nullptr) {
        return 0;
    }
    llm_graph_context & g = *hctx->graph;
    return lgb_add_value_handle_locked(*hctx, ggml_rope_ext(
                g.ctx0, x, pos, nullptr, (int) n_rot, g.rope_type, g.n_ctx_orig,
                g.freq_base, g.freq_scale, g.ext_factor, g.attn_factor, g.beta_fast, g.beta_slow));
}

lgb_value lgb_rope_ext_back(lgb_context ctx, lgb_value x_handle, lgb_value pos_handle, uint32_t n_rot) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "rope_ext_back")) {
        return 0;
    }
    ggml_tensor * x = lgb_get_value_handle_locked(*hctx, x_handle, "rope_ext_back");
    ggml_tensor * pos = lgb_get_value_handle_locked(*hctx, pos_handle, "rope_ext_back");
    if (x == nullptr || pos == nullptr) {
        return 0;
    }
    llm_graph_context & g = *hctx->graph;
    return lgb_add_value_handle_locked(*hctx, ggml_rope_ext_back(
                g.ctx0, x, pos, nullptr, (int) n_rot, g.rope_type, g.n_ctx_orig,
                g.freq_base, g.freq_scale, g.ext_factor, g.attn_factor, g.beta_fast, g.beta_slow));
}

lgb_value lgb_self_attn_kv(lgb_context ctx, uint32_t layer, lgb_value q_handle, lgb_value k_handle, lgb_value v_handle, lgb_tensor wo_handle, lgb_f32 scale) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "self_attn_kv")) {
        return 0;
    }
    ggml_tensor * q = lgb_get_value_handle_locked(*hctx, q_handle, "self_attn_kv");
    ggml_tensor * k = lgb_get_value_handle_locked(*hctx, k_handle, "self_attn_kv");
    ggml_tensor * v = lgb_get_value_handle_locked(*hctx, v_handle, "self_attn_kv");
    ggml_tensor * wo = lgb_get_tensor_handle_locked(*hctx, wo_handle, "self_attn_kv");
    if (q == nullptr || k == nullptr || v == nullptr || wo == nullptr) {
        return 0;
    }
    if (layer >= hctx->graph->hparams.n_layer) {
        lgb_set_error_locked(*hctx, "self_attn_kv layer out of range: " + std::to_string(layer));
        return 0;
    }
    if (hctx->inp_attn_kv == nullptr) {
        hctx->inp_attn_kv = hctx->graph->build_attn_inp_kv();
    }
    return lgb_add_value_handle_locked(*hctx, hctx->graph->build_attn(
                hctx->inp_attn_kv, wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr,
                lgb_f32_to_float(scale), (int) layer));
}

lgb_value lgb_apply_cvec(lgb_context ctx, lgb_value x_handle, uint32_t layer) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "apply_cvec")) {
        return 0;
    }
    ggml_tensor * x = lgb_get_value_handle_locked(*hctx, x_handle, "apply_cvec");
    if (x == nullptr) {
        return 0;
    }
    if (layer >= hctx->graph->hparams.n_layer) {
        lgb_set_error_locked(*hctx, "apply_cvec layer out of range: " + std::to_string(layer));
        return 0;
    }
    return lgb_add_value_handle_locked(*hctx, hctx->graph->build_cvec(x, (int) layer));
}

void lgb_return_embd(lgb_context ctx, lgb_value x_handle) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "return_embd")) {
        return;
    }
    ggml_tensor * x = lgb_get_value_handle_locked(*hctx, x_handle, "return_embd");
    if (x != nullptr) {
        hctx->graph->res->t_embd = x;
        ggml_build_forward_expand(hctx->graph->gf, x);
    }
}

void lgb_return_logits(lgb_context ctx, lgb_value x_handle) {
    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "return_logits")) {
        return;
    }
    ggml_tensor * x = lgb_get_value_handle_locked(*hctx, x_handle, "return_logits");
    if (x != nullptr) {
        hctx->graph->res->t_logits = x;
        ggml_build_forward_expand(hctx->graph->gf, x);
    }
}

void lgb_mark(lgb_context ctx, lgb_value value_handle, const char * name, uint32_t name_len, int32_t layer) {
    if (name == nullptr || name_len == 0 || name_len > LGB_PLUGIN_MAX_NAME_LEN) {
        return;
    }

    std::lock_guard<std::mutex> lock(lgb_context_mutex());
    lgb_host_context * hctx = lgb_get_context_locked(ctx);
    if (hctx == nullptr || !lgb_is_build_context_locked(*hctx, "mark")) {
        return;
    }
    ggml_tensor * value = lgb_get_value_handle_locked(*hctx, value_handle, "mark");
    if (value != nullptr) {
        const std::string name_str(name, name + name_len);
        hctx->graph->cb(value, name_str.c_str(), layer);
    }
}

lgb_f32 lgb_api_f32_from_bits(uint32_t bits) {
    return bits;
}

lgb_f32 lgb_f32_rsqrt_u32(lgb_context ctx, uint32_t x) {
    if (x == 0) {
        std::lock_guard<std::mutex> lock(lgb_context_mutex());
        if (auto * hctx = lgb_get_context_locked(ctx)) {
            lgb_set_error_locked(*hctx, "f32_rsqrt_u32 called with zero");
        }
        return 0;
    }
    return lgb_f32_from_float(1.0f / sqrtf((float) x));
}

#if defined(_WIN32)

using lgb_native_library_handle = HMODULE;

std::string lgb_windows_error(DWORD error) {
    if (error == 0) {
        return "unknown error";
    }

    LPSTR buffer = nullptr;
    const DWORD size = FormatMessageA(
            FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
            nullptr, error, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR) &buffer, 0, nullptr);

    std::string message;
    if (size != 0 && buffer != nullptr) {
        message.assign(buffer, size);
        LocalFree(buffer);

        while (!message.empty() && (message.back() == '\n' || message.back() == '\r')) {
            message.pop_back();
        }
    } else {
        message = "unknown error";
    }

    return std::to_string((unsigned long) error) + ": " + message;
}

lgb_native_library_handle lgb_native_library_open(const char * path, std::string & error) {
    const UINT old_mode = SetErrorMode(SEM_FAILCRITICALERRORS);
    SetErrorMode(old_mode | SEM_FAILCRITICALERRORS);

    lgb_native_library_handle handle = LoadLibraryA(path);
    const DWORD error_code = handle == nullptr ? GetLastError() : ERROR_SUCCESS;

    SetErrorMode(old_mode);

    if (handle == nullptr) {
        error = lgb_windows_error(error_code);
    }
    return handle;
}

void lgb_native_library_close(lgb_native_library_handle handle) {
    if (handle != nullptr) {
        FreeLibrary(handle);
    }
}

template <typename T>
bool lgb_native_library_symbol(lgb_native_library_handle handle, const char * symbol, T & out, std::string & error) {
    const UINT old_mode = SetErrorMode(SEM_FAILCRITICALERRORS);
    SetErrorMode(old_mode | SEM_FAILCRITICALERRORS);

    FARPROC proc = GetProcAddress(handle, symbol);
    const DWORD error_code = proc == nullptr ? GetLastError() : ERROR_SUCCESS;

    SetErrorMode(old_mode);

    if (proc == nullptr) {
        error = lgb_windows_error(error_code);
        return false;
    }

    out = reinterpret_cast<T>(proc);
    return true;
}

template <typename T>
bool lgb_native_library_symbol_optional(lgb_native_library_handle handle, const char * symbol, T & out) {
    const UINT old_mode = SetErrorMode(SEM_FAILCRITICALERRORS);
    SetErrorMode(old_mode | SEM_FAILCRITICALERRORS);

    FARPROC proc = GetProcAddress(handle, symbol);

    SetErrorMode(old_mode);

    if (proc == nullptr) {
        out = nullptr;
        return false;
    }

    out = reinterpret_cast<T>(proc);
    return true;
}

#else

using lgb_native_library_handle = void *;

lgb_native_library_handle lgb_native_library_open(const char * path, std::string & error) {
    dlerror();
    lgb_native_library_handle handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        const char * err = dlerror();
        error = err != nullptr ? err : "unknown dlopen error";
    }
    return handle;
}

void lgb_native_library_close(lgb_native_library_handle handle) {
    if (handle != nullptr) {
        dlclose(handle);
    }
}

template <typename T>
bool lgb_native_library_symbol(lgb_native_library_handle handle, const char * symbol, T & out, std::string & error) {
    dlerror();
    void * proc = dlsym(handle, symbol);
    const char * err = dlerror();
    if (err != nullptr) {
        error = err;
        return false;
    }
    if (proc == nullptr) {
        error = "symbol resolved to null";
        return false;
    }

    out = reinterpret_cast<T>(proc);
    return true;
}

template <typename T>
bool lgb_native_library_symbol_optional(lgb_native_library_handle handle, const char * symbol, T & out) {
    dlerror();
    void * proc = dlsym(handle, symbol);
    const char * err = dlerror();
    if (err != nullptr || proc == nullptr) {
        out = nullptr;
        return false;
    }

    out = reinterpret_cast<T>(proc);
    return true;
}

#endif

class lgb_native_plugin {
public:
    lgb_native_plugin() = default;

    ~lgb_native_plugin() {
        close();
    }

    lgb_native_plugin(const lgb_native_plugin &) = delete;
    lgb_native_plugin & operator=(const lgb_native_plugin &) = delete;

    bool load(const char * path, std::string & error) {
        if (path == nullptr || path[0] == '\0') {
            error = "custom architecture plugin path is empty";
            return false;
        }
        if (handle != nullptr) {
            error = "custom architecture plugin is already loaded";
            return false;
        }

        std::string native_error;
        handle = lgb_native_library_open(path, native_error);
        if (handle == nullptr) {
            error = "failed to load custom architecture plugin '" + std::string(path) + "': " + native_error;
            return false;
        }

        if (!lgb_native_library_symbol(handle, LGB_PLUGIN_INIT_SYMBOL, init_fn, native_error)) {
            error = "failed to resolve symbol '" + std::string(LGB_PLUGIN_INIT_SYMBOL) +
                    "' in custom architecture plugin '" + std::string(path) + "': " + native_error;
            close();
            return false;
        }

        lgb_native_library_symbol_optional(handle, LGB_PLUGIN_DECLARE_MODEL_SYMBOL, declare_model_fn);
        lgb_native_library_symbol_optional(handle, LGB_PLUGIN_BUILD_GRAPH_SYMBOL, build_graph_fn);

        api = {};
        api.abi_version = LGB_ABI_VERSION;
        api.log = lgb_host_log;
        api.set_error = lgb_set_error;
        api.has_error = lgb_has_error;
        api.declare_tensor = lgb_declare_tensor;
        api.declare_tensor_0 = lgb_declare_tensor_0;
        api.declare_tensor_1 = lgb_declare_tensor_1;
        api.declare_tensor_2 = lgb_declare_tensor_2;
        api.hparam_u32 = lgb_hparam_u32;
        api.hparam_f32 = lgb_hparam_f32;
        api.tensor_0 = lgb_tensor_0;
        api.tensor_1 = lgb_tensor_1;
        api.tensor_2 = lgb_tensor_2;
        api.tensor_optional_0 = lgb_tensor_optional_0;
        api.tensor_optional_1 = lgb_tensor_optional_1;
        api.tensor_is_valid = lgb_tensor_is_valid;
        api.tensor_value = lgb_tensor_value;
        api.input_embedding = lgb_input_embedding;
        api.input_pos = lgb_input_pos;
        api.input_out_ids = lgb_input_out_ids;
        api.linear = lgb_linear;
        api.rms_norm = lgb_rms_norm;
        api.rms_norm_w = lgb_rms_norm_w;
        api.reshape_3d = lgb_reshape_3d;
        api.cast_f32 = lgb_cast_f32;
        api.add = lgb_add;
        api.mul = lgb_mul;
        api.silu = lgb_silu;
        api.get_rows = lgb_get_rows;
        api.rope_ext = lgb_rope_ext;
        api.rope_ext_back = lgb_rope_ext_back;
        api.self_attn_kv = lgb_self_attn_kv;
        api.apply_cvec = lgb_apply_cvec;
        api.return_embd = lgb_return_embd;
        api.return_logits = lgb_return_logits;
        api.mark = lgb_mark;
        api.f32_from_bits = lgb_api_f32_from_bits;
        api.f32_rsqrt_u32 = lgb_f32_rsqrt_u32;

        const int status = init_fn(&api, LGB_ABI_VERSION);
        if (status != LGB_OK) {
            if (status == LGB_ERR_UNSUPPORTED_ABI) {
                error = "custom architecture plugin '" + std::string(path) +
                        "' does not support LGB ABI version " + std::to_string((unsigned) LGB_ABI_VERSION) +
                        " (lgb_plugin_init returned LGB_ERR_UNSUPPORTED_ABI)";
            } else {
                error = "custom architecture plugin '" + std::string(path) +
                        "' lgb_plugin_init failed with " + lgb_status_name(status) +
                        " (" + std::to_string(status) + ")";
            }
            close();
            return false;
        }

        return true;
    }

    bool has_declare_model() const {
        return declare_model_fn != nullptr;
    }

    bool declare_model(lgb_context ctx, std::string & error) const {
        if (declare_model_fn == nullptr) {
            return true;
        }

        const int status = declare_model_fn(ctx);
        if (status != LGB_OK) {
            error = "custom architecture plugin lgb_plugin_declare_model failed with " +
                    std::string(lgb_status_name(status)) + " (" + std::to_string(status) + ")";
            return false;
        }

        return true;
    }

    bool has_build_graph() const {
        return build_graph_fn != nullptr;
    }

    bool build_graph(lgb_context ctx, std::string & error) const {
        if (build_graph_fn == nullptr) {
            error = "custom architecture plugin does not export lgb_plugin_build_graph";
            return false;
        }

        const int status = build_graph_fn(ctx);
        if (status != LGB_OK) {
            error = "custom architecture plugin lgb_plugin_build_graph failed with " +
                    std::string(lgb_status_name(status)) + " (" + std::to_string(status) + ")";
            return false;
        }

        return true;
    }

private:
    void close() {
        if (handle != nullptr) {
            lgb_native_library_close(handle);
            handle = nullptr;
        }
        init_fn = nullptr;
        declare_model_fn = nullptr;
        build_graph_fn = nullptr;
        api = {};
    }

    lgb_native_library_handle handle = nullptr;
    lgb_plugin_init_fn init_fn = nullptr;
    lgb_plugin_declare_model_fn declare_model_fn = nullptr;
    lgb_plugin_build_graph_fn build_graph_fn = nullptr;
    lgb_api api = {};
};

struct lgb_plugin_loader_state {
    std::once_flag once;
    bool ok = true;
    std::unique_ptr<lgb_native_plugin> plugin;
};

lgb_plugin_loader_state & lgb_plugin_loader() {
    static lgb_plugin_loader_state state;
    return state;
}

} // namespace

bool llama_graph_builder_plugin_load_from_env() {
    auto & state = lgb_plugin_loader();

    std::call_once(state.once, []() {
        auto & state_once = lgb_plugin_loader();
        const char * path = std::getenv(LGB_PLUGIN_ENV_VAR);
        if (path == nullptr || path[0] == '\0') {
            return;
        }

        LLAMA_LOG_WARN("llama_graph_builder_plugin_load_from_env: native custom architecture plugin loading is enabled; this is unsafe and for development only\n");
        LLAMA_LOG_INFO("llama_graph_builder_plugin_load_from_env: loading custom architecture plugin from '%s'\n", path);

        std::unique_ptr<lgb_native_plugin> plugin(new lgb_native_plugin());
        std::string error;
        if (!plugin->load(path, error)) {
            state_once.ok = false;
            LLAMA_LOG_ERROR("llama_graph_builder_plugin_load_from_env: %s\n", error.c_str());
            return;
        }

        state_once.plugin = std::move(plugin);
        LLAMA_LOG_INFO("llama_graph_builder_plugin_load_from_env: custom architecture plugin initialized with LGB ABI version %u\n",
                (unsigned) LGB_ABI_VERSION);
    });

    return state.ok;
}

bool llama_graph_builder_plugin_declare_model(llama_model & model) {
    if (!llama_graph_builder_plugin_load_from_env()) {
        return false;
    }

    auto & state = lgb_plugin_loader();
    if (!state.plugin || !state.plugin->has_declare_model()) {
        return true;
    }

    model.custom_tensors.reset(new llama_graph_builder_registry());
    lgb_context ctx = lgb_context_create(model, *model.custom_tensors);

    std::string error;
    const bool ok = state.plugin->declare_model(ctx, error);
    std::string context_error = lgb_context_destroy(ctx);

    if (!ok) {
        LLAMA_LOG_ERROR("llama_graph_builder_plugin_declare_model: %s\n", error.c_str());
        model.custom_tensors.reset();
        return false;
    }
    if (!context_error.empty()) {
        LLAMA_LOG_ERROR("llama_graph_builder_plugin_declare_model: %s\n", context_error.c_str());
        model.custom_tensors.reset();
        return false;
    }

    LLAMA_LOG_INFO("llama_graph_builder_plugin_declare_model: custom architecture plugin declared %zu tensor(s)\n",
            model.custom_tensors->size());
    return true;
}

bool llama_graph_builder_plugin_build_graph_enabled() {
    if (!llama_graph_builder_plugin_load_from_env()) {
        return false;
    }

    auto & state = lgb_plugin_loader();
    if (!state.plugin || !state.plugin->has_build_graph()) {
        return false;
    }

    const char * enabled = std::getenv(LGB_PLUGIN_BUILD_GRAPH_ENV_VAR);
    return enabled != nullptr && enabled[0] != '\0' && !(enabled[0] == '0' && enabled[1] == '\0');
}

bool llama_graph_builder_plugin_build_graph(const llama_model & model, llm_graph_context & graph) {
    if (!llama_graph_builder_plugin_build_graph_enabled()) {
        return false;
    }

    auto & state = lgb_plugin_loader();
    GGML_ASSERT(state.plugin && state.plugin->has_build_graph());

    lgb_context ctx = lgb_context_create(model, graph);

    std::string error;
    const bool ok = state.plugin->build_graph(ctx, error);
    std::string context_error = lgb_context_destroy(ctx);

    if (!ok) {
        LLAMA_LOG_ERROR("llama_graph_builder_plugin_build_graph: %s\n", error.c_str());
        return false;
    }
    if (!context_error.empty()) {
        LLAMA_LOG_ERROR("llama_graph_builder_plugin_build_graph: %s\n", context_error.c_str());
        return false;
    }
    if (graph.res->t_logits == nullptr && graph.res->t_embd == nullptr) {
        LLAMA_LOG_ERROR("llama_graph_builder_plugin_build_graph: plugin did not return logits or embeddings\n");
        return false;
    }

    return true;
}
