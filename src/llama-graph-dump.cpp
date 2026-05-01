#include "llama-graph-dump.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"

#include <fstream>
#include <sstream>
#include <unordered_map>

namespace {

std::string json_escape(const char * s) {
    std::string out;
    if (s == nullptr) {
        return out;
    }
    for (const unsigned char c : std::string(s)) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) c);
                    out += buf;
                } else {
                    out.push_back((char) c);
                }
                break;
        }
    }
    return out;
}

void dump_shape(std::ostream & os, const ggml_tensor * t) {
    os << '[';
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (i) {
            os << ',';
        }
        os << t->ne[i];
    }
    os << ']';
}

} // namespace

std::string llama_graph_dump_json(const ggml_cgraph * gf, const llm_graph_params & params, const char * impl) {
    std::ostringstream os;

    std::unordered_map<const ggml_tensor *, int> node_ids;
    const int n_nodes = gf ? ggml_graph_n_nodes(const_cast<ggml_cgraph *>(gf)) : 0;
    node_ids.reserve(n_nodes);
    for (int i = 0; i < n_nodes; ++i) {
        node_ids[ggml_graph_node(const_cast<ggml_cgraph *>(gf), i)] = i;
    }

    os << "{\n";
    os << "  \"arch\": \"" << json_escape(llm_arch_name(params.arch)) << "\",\n";
    os << "  \"impl\": \"" << json_escape(impl ? impl : "unknown") << "\",\n";
    os << "  \"n_tokens\": " << params.ubatch.n_tokens << ",\n";
    os << "  \"n_outputs\": " << params.n_outputs << ",\n";
    os << "  \"flash_attn\": " << (params.cparams.flash_attn ? "true" : "false") << ",\n";
    os << "  \"nodes\": [\n";

    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = ggml_graph_node(const_cast<ggml_cgraph *>(gf), i);
        os << "    {\n";
        os << "      \"id\": " << i << ",\n";
        os << "      \"name\": \"" << json_escape(node->name) << "\",\n";
        os << "      \"op\": \"" << json_escape(ggml_op_name(node->op)) << "\",\n";
        os << "      \"type\": \"" << json_escape(ggml_type_name(node->type)) << "\",\n";
        os << "      \"shape\": ";
        dump_shape(os, node);
        os << ",\n";

        os << "      \"src\": [";
        bool first_src = true;
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = node->src[j];
            if (src == nullptr) {
                continue;
            }
            if (!first_src) {
                os << ", ";
            }
            first_src = false;
            auto it = node_ids.find(src);
            if (it != node_ids.end()) {
                os << "{\"kind\":\"node\",\"id\":" << it->second << "}";
            } else {
                os << "{\"kind\":\"tensor\",\"name\":\"" << json_escape(src->name) << "\"}";
            }
        }
        os << "],\n";

        os << "      \"view\": ";
        if (node->view_src) {
            auto it = node_ids.find(node->view_src);
            os << "{\"offset\":" << node->view_offs << ",";
            if (it != node_ids.end()) {
                os << "\"kind\":\"node\",\"id\":" << it->second;
            } else {
                os << "\"kind\":\"tensor\",\"name\":\"" << json_escape(node->view_src->name) << "\"";
            }
            os << "}";
        } else {
            os << "null";
        }
        os << ",\n";

        os << "      \"op_params\": [";
        constexpr int n_op_params = GGML_MAX_OP_PARAMS / (int) sizeof(int32_t);
        for (int j = 0; j < n_op_params; ++j) {
            if (j) {
                os << ',';
            }
            os << node->op_params[j];
        }
        os << "]\n";
        os << "    }" << (i + 1 == n_nodes ? "\n" : ",\n");
    }

    os << "  ]\n";
    os << "}\n";
    return os.str();
}

void llama_graph_dump_json_to_file(const ggml_cgraph * gf, const llm_graph_params & params, const char * impl, const char * path) {
    if (path == nullptr || path[0] == '\0') {
        return;
    }

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        LLAMA_LOG_ERROR("llama_graph_dump_json_to_file: failed to open '%s'\n", path);
        return;
    }

    const std::string json = llama_graph_dump_json(gf, params, impl);
    out.write(json.data(), (std::streamsize) json.size());
    if (!out) {
        LLAMA_LOG_ERROR("llama_graph_dump_json_to_file: failed to write '%s'\n", path);
    }
}

void llama_graph_dump_dot_to_file(const ggml_cgraph * gf, const char * path) {
    if (path == nullptr || path[0] == '\0') {
        return;
    }
    ggml_graph_dump_dot(gf, nullptr, path);
}
