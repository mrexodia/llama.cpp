#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cctype>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

static void print_usage(char ** argv) {
    std::fprintf(stderr,
            "usage: %s -m model.gguf [-f prompt.txt | -p prompt] [-ngl layers] [--top-k n] [--ctx n] [--flash-attn on|off|auto] [--no-kqv-offload] [--no-op-offload] [--trace-nan|--trace-stop] [--trace-match name]\n",
            argv[0]);
}

static bool read_file(const std::string & path, std::string & out) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return false;
    }

    out.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    return true;
}

static std::string escaped_piece(const llama_vocab * vocab, llama_token id) {
    std::string buf(128, '\0');
    int n = llama_token_to_piece(vocab, id, buf.data(), (int) buf.size(), 0, true);
    if (n < 0) {
        buf.assign((size_t) -n, '\0');
        n = llama_token_to_piece(vocab, id, buf.data(), (int) buf.size(), 0, true);
    }
    if (n < 0) {
        return "<piece-error>";
    }

    buf.resize((size_t) n);

    std::string out;
    out.reserve(buf.size());
    for (unsigned char ch : buf) {
        switch (ch) {
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            default:
                if (std::isprint(ch)) {
                    out.push_back((char) ch);
                } else {
                    char tmp[8];
                    std::snprintf(tmp, sizeof(tmp), "\\x%02X", ch);
                    out += tmp;
                }
                break;
        }
    }

    return out.empty() ? "<empty>" : out;
}

struct candidate {
    llama_token id;
    float logit;
};

struct trace_data {
    std::vector<uint8_t> buf;
    std::vector<std::string> matches;
    bool stop_on_nan = false;
    bool saw_nan = false;
};

static float tensor_value_as_float(const uint8_t * data, ggml_type type, size_t offset) {
    switch (type) {
        case GGML_TYPE_F32:
            return *(const float *) (data + offset);
        case GGML_TYPE_F16:
            return ggml_fp16_to_fp32(*(const ggml_fp16_t *) (data + offset));
        case GGML_TYPE_BF16:
            return ggml_bf16_to_fp32(*(const ggml_bf16_t *) (data + offset));
        case GGML_TYPE_I32:
            return (float) *(const int32_t *) (data + offset);
        case GGML_TYPE_I16:
            return (float) *(const int16_t *) (data + offset);
        case GGML_TYPE_I8:
            return (float) *(const int8_t *) (data + offset);
        default:
            return 0.0f;
    }
}

static bool trace_cb_eval(ggml_tensor * t, bool ask, void * user_data) {
    if (ask) {
        return true;
    }

    if (ggml_is_quantized(t->type)) {
        return true;
    }

    auto * td = (trace_data *) user_data;
    const size_t nbytes = ggml_nbytes(t);
    const bool is_host = ggml_backend_buffer_is_host(t->buffer);
    const uint8_t * data = nullptr;
    if (is_host) {
        data = (const uint8_t *) t->data;
    } else {
        td->buf.resize(nbytes);
        ggml_backend_tensor_get(t, td->buf.data(), 0, nbytes);
        data = td->buf.data();
    }

    int64_t n_nan = 0;
    int64_t n_inf = 0;
    int64_t bad_i0 = -1;
    int64_t bad_i1 = -1;
    int64_t bad_i2 = -1;
    int64_t bad_i3 = -1;
    double sum = 0.0;
    float v_min = std::numeric_limits<float>::infinity();
    float v_max = -std::numeric_limits<float>::infinity();

    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    const size_t off = i3*t->nb[3] + i2*t->nb[2] + i1*t->nb[1] + i0*t->nb[0];
                    const float v = tensor_value_as_float(data, t->type, off);
                    if (std::isnan(v)) {
                        if (bad_i0 < 0) { bad_i0 = i0; bad_i1 = i1; bad_i2 = i2; bad_i3 = i3; }
                        ++n_nan;
                    } else if (std::isinf(v)) {
                        if (bad_i0 < 0) { bad_i0 = i0; bad_i1 = i1; bad_i2 = i2; bad_i3 = i3; }
                        ++n_inf;
                    } else {
                        v_min = std::min(v_min, v);
                        v_max = std::max(v_max, v);
                        sum += v;
                    }
                }
            }
        }
    }

    bool matched = false;
    for (const std::string & match : td->matches) {
        if (std::strstr(t->name, match.c_str()) != nullptr) {
            matched = true;
            break;
        }
    }

    if (n_nan || n_inf || matched) {
        double max_abs_sum32 = 0.0;
        if (t->type == GGML_TYPE_F32 && t->ne[0] >= 32) {
            for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
                for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
                    for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                        for (int64_t ib = 0; ib < t->ne[0] / 32; ++ib) {
                            double block_sum = 0.0;
                            for (int64_t ii = 0; ii < 32; ++ii) {
                                const int64_t i0 = 32*ib + ii;
                                const size_t off = i3*t->nb[3] + i2*t->nb[2] + i1*t->nb[1] + i0*t->nb[0];
                                block_sum += tensor_value_as_float(data, t->type, off);
                            }
                            max_abs_sum32 = std::max(max_abs_sum32, std::fabs(block_sum));
                        }
                    }
                }
            }
        }

        td->saw_nan = td->saw_nan || n_nan > 0;
        std::printf("TRACE_%s name=%s op=%s type=%s ne=[%lld,%lld,%lld,%lld] nan=%lld inf=%lld first_bad=[%lld,%lld,%lld,%lld] min=%g max=%g sum=%g max_abs_sum32=%g\n",
                (n_nan || n_inf) ? "BAD" : "STAT",
                t->name, ggml_op_desc(t), ggml_type_name(t->type),
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                (long long) n_nan, (long long) n_inf,
                (long long) bad_i0, (long long) bad_i1, (long long) bad_i2, (long long) bad_i3,
                v_min, v_max, sum, max_abs_sum32);
        if (td->stop_on_nan && n_nan > 0) {
            return false;
        }
    }

    return true;
}

static std::vector<candidate> top_logits(const float * logits, int n_vocab, int top_k) {
    std::vector<int> ids((size_t) n_vocab);
    std::iota(ids.begin(), ids.end(), 0);

    const int k = std::min(top_k, n_vocab);
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int a, int b) {
        return logits[a] > logits[b];
    });

    std::vector<candidate> out;
    out.reserve((size_t) k);
    for (int i = 0; i < k; ++i) {
        const int id = ids[(size_t) i];
        out.push_back({ id, logits[id] });
    }
    return out;
}

static void print_top(const char * label, const llama_vocab * vocab, const float * logits, int n_vocab, int top_k) {
    if (!logits) {
        std::printf("  %s: <null>\n", label);
        return;
    }

    const auto top = top_logits(logits, n_vocab, top_k);
    std::printf("  %s:\n", label);
    for (size_t i = 0; i < top.size(); ++i) {
        std::printf("    %2zu id=%6d logit=%9.4f piece=\"%s\"\n",
                i + 1, top[i].id, top[i].logit, escaped_piece(vocab, top[i].id).c_str());
    }
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string model_path;
    std::string prompt = "<|user|>What is your name?<|end|><|assistant|>";
    std::string prompt_file;
    int ngl = 99;
    int top_k = 12;
    int n_ctx = 128;
    bool add_special = false;
    bool parse_special = true;
    llama_flash_attn_type flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    bool offload_kqv = true;
    bool op_offload = true;
    bool trace_nan = false;
    bool trace_stop = false;
    trace_data td;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (std::strcmp(argv[i], "-p") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (std::strcmp(argv[i], "-f") == 0 && i + 1 < argc) {
            prompt_file = argv[++i];
        } else if (std::strcmp(argv[i], "-ngl") == 0 && i + 1 < argc) {
            ngl = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            top_k = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
            n_ctx = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--add-special") == 0) {
            add_special = true;
        } else if (std::strcmp(argv[i], "--no-parse-special") == 0) {
            parse_special = false;
        } else if (std::strcmp(argv[i], "--flash-attn") == 0 && i + 1 < argc) {
            const char * value = argv[++i];
            if (std::strcmp(value, "on") == 0) {
                flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            } else if (std::strcmp(value, "off") == 0) {
                flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            } else if (std::strcmp(value, "auto") == 0) {
                flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
            } else {
                print_usage(argv);
                return 1;
            }
        } else if (std::strcmp(argv[i], "--no-kqv-offload") == 0) {
            offload_kqv = false;
        } else if (std::strcmp(argv[i], "--no-op-offload") == 0) {
            op_offload = false;
        } else if (std::strcmp(argv[i], "--trace-nan") == 0) {
            trace_nan = true;
        } else if (std::strcmp(argv[i], "--trace-stop") == 0) {
            trace_nan = true;
            trace_stop = true;
        } else if (std::strcmp(argv[i], "--trace-match") == 0 && i + 1 < argc) {
            trace_nan = true;
            td.matches.push_back(argv[++i]);
        } else {
            print_usage(argv);
            return 1;
        }
    }

    if (model_path.empty()) {
        print_usage(argv);
        return 1;
    }

    if (!prompt_file.empty() && !read_file(prompt_file, prompt)) {
        std::fprintf(stderr, "failed to read prompt file: %s\n", prompt_file.c_str());
        return 1;
    }

    ggml_backend_load_all();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = ngl;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (!model) {
        std::fprintf(stderr, "failed to load model: %s\n", model_path.c_str());
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const int n_prompt = -llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), nullptr, 0, add_special, parse_special);
    if (n_prompt <= 0) {
        std::fprintf(stderr, "failed to estimate prompt token count\n");
        llama_model_free(model);
        return 1;
    }

    std::vector<llama_token> tokens((size_t) n_prompt);
    const int n_tok = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), tokens.data(), n_prompt, add_special, parse_special);
    if (n_tok < 0) {
        std::fprintf(stderr, "failed to tokenize prompt\n");
        llama_model_free(model);
        return 1;
    }
    tokens.resize((size_t) n_tok);

    n_ctx = std::max(n_ctx, (int) tokens.size() + 8);

    td.stop_on_nan = trace_stop;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = (uint32_t) n_ctx;
    ctx_params.n_batch = (uint32_t) tokens.size();
    ctx_params.n_ubatch = (uint32_t) tokens.size();
    ctx_params.flash_attn_type = flash_attn_type;
    ctx_params.offload_kqv = offload_kqv;
    ctx_params.op_offload = op_offload;
    if (trace_nan) {
        ctx_params.cb_eval = trace_cb_eval;
        ctx_params.cb_eval_user_data = &td;
    }
    ctx_params.no_perf = false;

    llama_context * ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        std::fprintf(stderr, "failed to create context\n");
        llama_model_free(model);
        return 1;
    }

    llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.token[i] = tokens[i];
        batch.pos[i] = (llama_pos) i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    batch.n_tokens = (int32_t) tokens.size();

    const int decode_status = llama_decode(ctx, batch);
    if (decode_status != 0) {
        std::fprintf(stderr, "llama_decode failed: %d\n", decode_status);
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    float * all_logits = llama_get_logits(ctx);

    std::printf("model=%s\n", model_path.c_str());
    std::printf("ngl=%d n_ctx=%d top_k=%d add_special=%s parse_special=%s flash_attn=%s offload_kqv=%s op_offload=%s\n",
            ngl, n_ctx, top_k, add_special ? "true" : "false", parse_special ? "true" : "false",
            llama_flash_attn_type_name(flash_attn_type), offload_kqv ? "true" : "false", op_offload ? "true" : "false");
    std::printf("prompt=%s\n", prompt.c_str());
    std::printf("tokens=%zu vocab=%d\n", tokens.size(), n_vocab);
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::printf("  [%zu] id=%6d piece=\"%s\"\n", i, tokens[i], escaped_piece(vocab, tokens[i]).c_str());
    }

    for (size_t i = 0; i < tokens.size(); ++i) {
        const float * raw = all_logits ? all_logits + i * (size_t) n_vocab : nullptr;
        const float * ith = llama_get_logits_ith(ctx, (int32_t) i);
        std::printf("\nrow=%zu input_id=%d input_piece=\"%s\"\n",
                i, tokens[i], escaped_piece(vocab, tokens[i]).c_str());
        print_top("raw-contiguous", vocab, raw, n_vocab, top_k);
        if (ith != raw) {
            print_top("llama_get_logits_ith", vocab, ith, n_vocab, top_k);
        }
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    return 0;
}
