#include "llama-graph-builder-api.h"

#include <stdint.h>

#if defined(_WIN32)
#    define LGB_EXPORT __declspec(dllexport)
#else
#    define LGB_EXPORT __attribute__((visibility("default")))
#endif

static const lgb_api * api;

static uint32_t len(const char * s) {
    uint32_t n = 0;
    while (s[n] != '\0') {
        ++n;
    }
    return n;
}

static lgb_tensor_decl tensor_decl(uint32_t n_dims, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        lgb_tensor_layer_role role, lgb_op_hint op_hint, lgb_tensor_required required = LGB_TENSOR_REQUIRED) {
    lgb_tensor_decl d = {};
    d.shape.n_dims = n_dims;
    d.shape.ne[0] = ne0;
    d.shape.ne[1] = ne1;
    d.shape.ne[2] = ne2;
    d.shape.ne[3] = ne3;
    d.role = role;
    d.op_hint = op_hint;
    d.required = required;
    return d;
}

static int declare_0(const char * name, const lgb_tensor_decl & d, lgb_context ctx) {
    return api->declare_tensor_0(ctx, name, len(name), &d);
}

static int declare_1(const char * pattern, const lgb_tensor_decl & d, uint32_t i, lgb_context ctx) {
    return api->declare_tensor_1(ctx, pattern, len(pattern), i, &d);
}

static lgb_tensor tensor_0(lgb_context ctx, const char * name) {
    return api->tensor_0(ctx, name, len(name));
}

static lgb_tensor tensor_1(lgb_context ctx, const char * pattern, uint32_t i) {
    return api->tensor_1(ctx, pattern, len(pattern), i);
}

static lgb_value value_f32(lgb_context ctx, lgb_tensor tensor) {
    lgb_value v = api->tensor_value(ctx, tensor);
    return v ? api->cast_f32(ctx, v) : 0;
}

static void mark(lgb_context ctx, lgb_value value, const char * name, int32_t layer) {
    api->mark(ctx, value, name, len(name), layer);
}

extern "C" LGB_EXPORT int lgb_plugin_init(const lgb_api * a, uint32_t abi_version) {
    if (!a || abi_version != LGB_ABI_VERSION || a->abi_version != LGB_ABI_VERSION) {
        return LGB_ERR_UNSUPPORTED_ABI;
    }
    if (!a->declare_tensor_0 || !a->declare_tensor_1 || !a->hparam_u32 || !a->hparam_f32 ||
            !a->tensor_0 || !a->tensor_1 || !a->tensor_value || !a->input_embedding ||
            !a->input_pos || !a->input_out_ids || !a->linear || !a->rms_norm ||
            !a->reshape_3d || !a->cast_f32 || !a->add || !a->mul || !a->silu ||
            !a->get_rows || !a->rope_ext_back || !a->self_attn_kv || !a->apply_cvec ||
            !a->return_embd || !a->return_logits || !a->f32_from_bits || !a->f32_rsqrt_u32 || !a->mark) {
        return LGB_ERR_UNSUPPORTED_ABI;
    }

    api = a;
    const char msg[] = "Talkie graph builder plugin initialized";
    api->log(0, LGB_LOG_INFO, msg, sizeof(msg) - 1);
    return LGB_OK;
}

extern "C" LGB_EXPORT int lgb_plugin_declare_model(lgb_context ctx) {
    const uint32_t n_layer = api->hparam_u32(ctx, LGB_HPARAM_N_LAYER, LGB_HPARAM_LAYER_GLOBAL, 0);
    const uint32_t n_embd  = api->hparam_u32(ctx, LGB_HPARAM_N_EMBD,  LGB_HPARAM_LAYER_GLOBAL, 0);
    const uint32_t n_vocab = api->hparam_u32(ctx, LGB_HPARAM_N_VOCAB, LGB_HPARAM_LAYER_GLOBAL, 0);
    const uint32_t n_ff    = api->hparam_u32(ctx, LGB_HPARAM_N_FF,    LGB_HPARAM_LAYER_GLOBAL, 0);
    const uint32_t n_head  = api->hparam_u32(ctx, LGB_HPARAM_N_HEAD,  LGB_HPARAM_LAYER_GLOBAL, 0);

    if (n_layer == 0 || n_embd == 0 || n_vocab == 0 || n_ff == 0 || n_head == 0) {
        return LGB_ERR_INVALID_ARGUMENT;
    }

    int rc = LGB_OK;
    rc = declare_0("embed.weight",     tensor_decl(2, n_embd, n_vocab, 0, 0, LGB_TENSOR_LAYER_INPUT,  LGB_OP_HINT_GET_ROWS), ctx); if (rc != LGB_OK) return rc;
    rc = declare_0("lm_head",          tensor_decl(2, n_embd, n_vocab, 0, 0, LGB_TENSOR_LAYER_OUTPUT, LGB_OP_HINT_MUL_MAT),  ctx); if (rc != LGB_OK) return rc;
    rc = declare_0("lm_head_gain.w_g", tensor_decl(1, 1,      0,       0, 0, LGB_TENSOR_LAYER_OUTPUT, LGB_OP_HINT_MUL),      ctx); if (rc != LGB_OK) return rc;

    for (uint32_t i = 0; i < n_layer; ++i) {
        rc = declare_1("blocks.%u.attn.attn_query.weight", tensor_decl(2, n_embd, n_embd, 0, 0, LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL_MAT), i, ctx); if (rc != LGB_OK) return rc;
        rc = declare_1("blocks.%u.attn.attn_key.weight",   tensor_decl(2, n_embd, n_embd, 0, 0, LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL_MAT), i, ctx); if (rc != LGB_OK) return rc;
        rc = declare_1("blocks.%u.attn.attn_value.weight", tensor_decl(2, n_embd, n_embd, 0, 0, LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL_MAT), i, ctx); if (rc != LGB_OK) return rc;
        rc = declare_1("blocks.%u.attn.attn_resid.weight", tensor_decl(2, n_embd, n_embd, 0, 0, LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL_MAT), i, ctx); if (rc != LGB_OK) return rc;
        rc = declare_1("blocks.%u.attn.head_gain.head_g",  tensor_decl(1, n_head, 0,      0, 0, LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL),     i, ctx); if (rc != LGB_OK) return rc;
        rc = declare_1("blocks.%u.attn_gain.a_g",          tensor_decl(1, 1,      0,      0, 0, LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL),     i, ctx); if (rc != LGB_OK) return rc;

        rc = declare_1("blocks.%u.mlp.mlp_gate.weight",    tensor_decl(2, n_embd, n_ff,   0, 0, LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL_MAT), i, ctx); if (rc != LGB_OK) return rc;
        rc = declare_1("blocks.%u.mlp.mlp_linear.weight",  tensor_decl(2, n_embd, n_ff,   0, 0, LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL_MAT), i, ctx); if (rc != LGB_OK) return rc;
        rc = declare_1("blocks.%u.mlp.mlp_resid.weight",   tensor_decl(2, n_ff,   n_embd, 0, 0, LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL_MAT), i, ctx); if (rc != LGB_OK) return rc;
        rc = declare_1("blocks.%u.mlp_gain.a_g",           tensor_decl(1, 1,      0,      0, 0, LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL),     i, ctx); if (rc != LGB_OK) return rc;
        rc = declare_1("blocks.%u.embed_skip.a_g",         tensor_decl(1, 1,      0,      0, 0, LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL),     i, ctx); if (rc != LGB_OK) return rc;
    }

    return LGB_OK;
}

extern "C" LGB_EXPORT int lgb_plugin_build_graph(lgb_context ctx) {
    const uint32_t n_layer = api->hparam_u32(ctx, LGB_HPARAM_N_LAYER,       LGB_HPARAM_LAYER_GLOBAL, 0);
    const uint32_t n_head  = api->hparam_u32(ctx, LGB_HPARAM_N_HEAD,        LGB_HPARAM_LAYER_GLOBAL, 0);
    const uint32_t d_head  = api->hparam_u32(ctx, LGB_HPARAM_N_EMBD_HEAD_K, LGB_HPARAM_LAYER_GLOBAL, 0);
    const uint32_t n_rot   = api->hparam_u32(ctx, LGB_HPARAM_N_ROT,         LGB_HPARAM_LAYER_GLOBAL, 0);
    const lgb_f32 eps      = api->hparam_f32(ctx, LGB_HPARAM_NORM_RMS_EPS,  LGB_HPARAM_LAYER_GLOBAL, api->f32_from_bits(0x3727c5ac));
    const lgb_f32 scale    = api->f32_rsqrt_u32(ctx, d_head);

    if (n_layer == 0 || n_head == 0 || d_head == 0 || n_rot == 0 || scale == 0) {
        return LGB_ERR_INVALID_ARGUMENT;
    }

    lgb_value x = api->input_embedding(ctx, tensor_0(ctx, "embed.weight"));
    x = api->rms_norm(ctx, x, eps);
    mark(ctx, x, "inp_norm", -1);

    const lgb_value e0 = x;
    const lgb_value pos = api->input_pos(ctx);
    const lgb_value out_ids = api->input_out_ids(ctx);

    for (uint32_t il = 0; il < n_layer; ++il) {
        lgb_value attn_norm = api->rms_norm(ctx, x, eps);
        mark(ctx, attn_norm, "attn_norm", (int32_t) il);

        lgb_value q = api->linear(ctx, tensor_1(ctx, "blocks.%u.attn.attn_query.weight", il), attn_norm);
        lgb_value k = api->linear(ctx, tensor_1(ctx, "blocks.%u.attn.attn_key.weight",   il), attn_norm);
        lgb_value v = api->linear(ctx, tensor_1(ctx, "blocks.%u.attn.attn_value.weight", il), attn_norm);

        q = api->reshape_3d(ctx, q, d_head, n_head, -1);
        k = api->reshape_3d(ctx, k, d_head, n_head, -1);
        v = api->reshape_3d(ctx, v, d_head, n_head, -1);

        q = api->rope_ext_back(ctx, q, pos, n_rot);
        k = api->rope_ext_back(ctx, k, pos, n_rot);

        q = api->rms_norm(ctx, q, eps);
        k = api->rms_norm(ctx, k, eps);

        lgb_value head_gain = value_f32(ctx, tensor_1(ctx, "blocks.%u.attn.head_gain.head_g", il));
        head_gain = api->reshape_3d(ctx, head_gain, 1, n_head, 1);
        q = api->mul(ctx, q, head_gain);

        mark(ctx, q, "Qcur", (int32_t) il);
        mark(ctx, k, "Kcur", (int32_t) il);
        mark(ctx, v, "Vcur", (int32_t) il);

        lgb_value attn = api->self_attn_kv(ctx, il, q, k, v, tensor_1(ctx, "blocks.%u.attn.attn_resid.weight", il), scale);
        mark(ctx, attn, "attn_out", (int32_t) il);

        lgb_value residual = x;
        lgb_value e = e0;
        if (il + 1 == n_layer) {
            attn = api->get_rows(ctx, attn, out_ids);
            residual = api->get_rows(ctx, residual, out_ids);
            e = api->get_rows(ctx, e, out_ids);
        }

        attn = api->mul(ctx, attn, value_f32(ctx, tensor_1(ctx, "blocks.%u.attn_gain.a_g", il)));
        mark(ctx, attn, "attn_gain", (int32_t) il);

        x = api->add(ctx, residual, attn);
        mark(ctx, x, "attn_resid", (int32_t) il);

        const lgb_value ffn_in = x;
        lgb_value m = api->rms_norm(ctx, ffn_in, eps);
        mark(ctx, m, "ffn_norm", (int32_t) il);

        lgb_value gate = api->linear(ctx, tensor_1(ctx, "blocks.%u.mlp.mlp_gate.weight", il), m);
        lgb_value up   = api->linear(ctx, tensor_1(ctx, "blocks.%u.mlp.mlp_linear.weight", il), m);
        m = api->mul(ctx, api->silu(ctx, gate), up);
        m = api->linear(ctx, tensor_1(ctx, "blocks.%u.mlp.mlp_resid.weight", il), m);
        mark(ctx, m, "ffn_out", (int32_t) il);

        m = api->mul(ctx, m, value_f32(ctx, tensor_1(ctx, "blocks.%u.mlp_gain.a_g", il)));
        mark(ctx, m, "mlp_gain", (int32_t) il);

        x = api->add(ctx, ffn_in, m);
        mark(ctx, x, "mlp_resid", (int32_t) il);

        lgb_value embed_skip = api->mul(ctx, e, value_f32(ctx, tensor_1(ctx, "blocks.%u.embed_skip.a_g", il)));
        mark(ctx, embed_skip, "embed_skip", (int32_t) il);

        x = api->add(ctx, x, embed_skip);
        x = api->apply_cvec(ctx, x, il);
        mark(ctx, x, "l_out", (int32_t) il);
    }

    lgb_value embd = api->rms_norm(ctx, x, eps);
    mark(ctx, embd, "result_norm", -1);
    api->return_embd(ctx, embd);

    lgb_value logits = api->linear(ctx, tensor_0(ctx, "lm_head"), embd);
    logits = api->mul(ctx, logits, value_f32(ctx, tensor_0(ctx, "lm_head_gain.w_g")));
    mark(ctx, logits, "result_output", -1);
    api->return_logits(ctx, logits);

    return LGB_OK;
}
