#include "llama-graph-builder-api.h"

#include <stdint.h>

#if defined(_WIN32)
#    define LGB_EXPORT __declspec(dllexport)
#else
#    define LGB_EXPORT __attribute__((visibility("default")))
#endif

static const lgb_api * api;

static uint32_t len(const char * s) { uint32_t n = 0; while (s[n]) { ++n; } return n; }

static lgb_tensor_decl decl(uint32_t n_dims, int64_t ne0, int64_t ne1, lgb_tensor_layer_role role, lgb_op_hint op, lgb_tensor_required req = LGB_TENSOR_REQUIRED) {
    lgb_tensor_decl d = {};
    d.shape.n_dims = n_dims;
    d.shape.ne[0] = ne0;
    d.shape.ne[1] = ne1;
    d.role = role;
    d.op_hint = op;
    d.required = req;
    return d;
}

static int d0(lgb_context ctx, const char * name, const lgb_tensor_decl & d) { return api->declare_tensor_0(ctx, name, len(name), &d); }
static int d1(lgb_context ctx, const char * pattern, uint32_t i, const lgb_tensor_decl & d) { return api->declare_tensor_1(ctx, pattern, len(pattern), i, &d); }
static lgb_tensor t0(lgb_context ctx, const char * name) { return api->tensor_0(ctx, name, len(name)); }
static lgb_tensor t1(lgb_context ctx, const char * pattern, uint32_t i) { return api->tensor_1(ctx, pattern, len(pattern), i); }
static void mark(lgb_context ctx, lgb_value v, const char * name, int32_t layer) { api->mark(ctx, v, name, len(name), layer); }

extern "C" LGB_EXPORT int lgb_plugin_init(const lgb_api * a, uint32_t abi_version) {
    if (!a || abi_version != LGB_ABI_VERSION || a->abi_version != LGB_ABI_VERSION || !a->rms_norm_w || !a->rope_ext || !a->tensor_optional_0) {
        return LGB_ERR_UNSUPPORTED_ABI;
    }
    api = a;
    return LGB_OK;
}

extern "C" LGB_EXPORT int lgb_plugin_declare_model(lgb_context ctx) {
    const uint32_t L  = api->hparam_u32(ctx, LGB_HPARAM_N_LAYER,       LGB_HPARAM_LAYER_GLOBAL, 0);
    const uint32_t E  = api->hparam_u32(ctx, LGB_HPARAM_N_EMBD,        LGB_HPARAM_LAYER_GLOBAL, 0);
    const uint32_t V  = api->hparam_u32(ctx, LGB_HPARAM_N_VOCAB,       LGB_HPARAM_LAYER_GLOBAL, 0);
    const uint32_t F  = api->hparam_u32(ctx, LGB_HPARAM_N_FF,          LGB_HPARAM_LAYER_GLOBAL, 0);
    const uint32_t H  = api->hparam_u32(ctx, LGB_HPARAM_N_HEAD,        LGB_HPARAM_LAYER_GLOBAL, 0);
    const uint32_t HK = api->hparam_u32(ctx, LGB_HPARAM_N_HEAD_KV,     LGB_HPARAM_LAYER_GLOBAL, 0);
    const uint32_t D  = api->hparam_u32(ctx, LGB_HPARAM_N_EMBD_HEAD_K, LGB_HPARAM_LAYER_GLOBAL, 0);
    if (!L || !E || !V || !F || !H || !HK || !D) return LGB_ERR_INVALID_ARGUMENT;

    int rc = LGB_OK;
    rc = d0(ctx, "token_embd.weight",  decl(2, E, V, LGB_TENSOR_LAYER_INPUT,  LGB_OP_HINT_GET_ROWS)); if (rc) return rc;
    rc = d0(ctx, "output_norm.weight", decl(1, E, 0, LGB_TENSOR_LAYER_OUTPUT, LGB_OP_HINT_MUL));      if (rc) return rc;
    rc = d0(ctx, "output.weight",      decl(2, E, V, LGB_TENSOR_LAYER_OUTPUT, LGB_OP_HINT_MUL_MAT, LGB_TENSOR_OPTIONAL)); if (rc) return rc;

    for (uint32_t i = 0; i < L; ++i) {
        rc = d1(ctx, "blk.%u.attn_norm.weight",   i, decl(1, E,     0, LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL));     if (rc) return rc;
        rc = d1(ctx, "blk.%u.attn_q.weight",      i, decl(2, E, H*D,  LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL_MAT)); if (rc) return rc;
        rc = d1(ctx, "blk.%u.attn_k.weight",      i, decl(2, E, HK*D, LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL_MAT)); if (rc) return rc;
        rc = d1(ctx, "blk.%u.attn_v.weight",      i, decl(2, E, HK*D, LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL_MAT)); if (rc) return rc;
        rc = d1(ctx, "blk.%u.attn_output.weight", i, decl(2, H*D, E,  LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL_MAT)); if (rc) return rc;
        rc = d1(ctx, "blk.%u.ffn_norm.weight",    i, decl(1, E, 0,    LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL));     if (rc) return rc;
        rc = d1(ctx, "blk.%u.ffn_gate.weight",    i, decl(2, E, F,    LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL_MAT)); if (rc) return rc;
        rc = d1(ctx, "blk.%u.ffn_up.weight",      i, decl(2, E, F,    LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL_MAT)); if (rc) return rc;
        rc = d1(ctx, "blk.%u.ffn_down.weight",    i, decl(2, F, E,    LGB_TENSOR_LAYER_REPEATING, LGB_OP_HINT_MUL_MAT)); if (rc) return rc;
    }
    return LGB_OK;
}

extern "C" LGB_EXPORT int lgb_plugin_build_graph(lgb_context ctx) {
    const uint32_t L  = api->hparam_u32(ctx, LGB_HPARAM_N_LAYER,       LGB_HPARAM_LAYER_GLOBAL, 0);
    const uint32_t H  = api->hparam_u32(ctx, LGB_HPARAM_N_HEAD,        LGB_HPARAM_LAYER_GLOBAL, 0);
    const uint32_t HK = api->hparam_u32(ctx, LGB_HPARAM_N_HEAD_KV,     LGB_HPARAM_LAYER_GLOBAL, 0);
    const uint32_t D  = api->hparam_u32(ctx, LGB_HPARAM_N_EMBD_HEAD_K, LGB_HPARAM_LAYER_GLOBAL, 0);
    const uint32_t R  = api->hparam_u32(ctx, LGB_HPARAM_N_ROT,         LGB_HPARAM_LAYER_GLOBAL, 0);
    const lgb_f32 eps = api->hparam_f32(ctx, LGB_HPARAM_NORM_RMS_EPS,  LGB_HPARAM_LAYER_GLOBAL, api->f32_from_bits(0x3727c5ac));
    const lgb_f32 scale = api->f32_rsqrt_u32(ctx, D);
    if (!L || !H || !HK || !D || !R || !scale) return LGB_ERR_INVALID_ARGUMENT;

    const lgb_tensor tok = t0(ctx, "token_embd.weight");
    lgb_value x = api->input_embedding(ctx, tok);
    lgb_value pos = api->input_pos(ctx);
    lgb_value out_ids = api->input_out_ids(ctx);

    for (uint32_t il = 0; il < L; ++il) {
        lgb_value residual = x;
        lgb_value cur = api->rms_norm_w(ctx, x, t1(ctx, "blk.%u.attn_norm.weight", il), eps);
        mark(ctx, cur, "attn_norm", (int32_t) il);

        lgb_value q = api->reshape_3d(ctx, api->linear(ctx, t1(ctx, "blk.%u.attn_q.weight", il), cur), D, H, -1);
        lgb_value k = api->reshape_3d(ctx, api->linear(ctx, t1(ctx, "blk.%u.attn_k.weight", il), cur), D, HK, -1);
        lgb_value v = api->reshape_3d(ctx, api->linear(ctx, t1(ctx, "blk.%u.attn_v.weight", il), cur), D, HK, -1);
        q = api->rope_ext(ctx, q, pos, R);
        k = api->rope_ext(ctx, k, pos, R);
        mark(ctx, q, "Qcur", (int32_t) il);
        mark(ctx, k, "Kcur", (int32_t) il);
        mark(ctx, v, "Vcur", (int32_t) il);

        cur = api->self_attn_kv(ctx, il, q, k, v, t1(ctx, "blk.%u.attn_output.weight", il), scale);
        mark(ctx, cur, "attn_out", (int32_t) il);
        if (il + 1 == L) {
            cur = api->get_rows(ctx, cur, out_ids);
            residual = api->get_rows(ctx, residual, out_ids);
        }
        x = api->add(ctx, cur, residual);
        mark(ctx, x, "ffn_inp", (int32_t) il);

        residual = x;
        cur = api->rms_norm_w(ctx, x, t1(ctx, "blk.%u.ffn_norm.weight", il), eps);
        mark(ctx, cur, "ffn_norm", (int32_t) il);
        lgb_value gate = api->linear(ctx, t1(ctx, "blk.%u.ffn_gate.weight", il), cur);
        lgb_value up   = api->linear(ctx, t1(ctx, "blk.%u.ffn_up.weight", il), cur);
        cur = api->mul(ctx, api->silu(ctx, gate), up);
        cur = api->linear(ctx, t1(ctx, "blk.%u.ffn_down.weight", il), cur);
        mark(ctx, cur, "ffn_out", (int32_t) il);
        x = api->add(ctx, cur, residual);
        x = api->apply_cvec(ctx, x, il);
        mark(ctx, x, "l_out", (int32_t) il);
    }

    lgb_value embd = api->rms_norm_w(ctx, x, t0(ctx, "output_norm.weight"), eps);
    mark(ctx, embd, "result_norm", -1);
    api->return_embd(ctx, embd);

    lgb_tensor out = api->tensor_optional_0(ctx, "output.weight", len("output.weight"));
    if (!api->tensor_is_valid(ctx, out)) {
        out = tok;
    }
    lgb_value logits = api->linear(ctx, out, embd);
    mark(ctx, logits, "result_output", -1);
    api->return_logits(ctx, logits);
    return LGB_OK;
}
