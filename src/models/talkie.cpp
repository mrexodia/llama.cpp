#include "models.h"

llm_build_talkie::llm_build_talkie(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_k();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_v());
    GGML_ASSERT(n_embd_head == n_rot);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);
    inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1);
    cb(inpL, "inp_norm", -1);

    ggml_tensor * e_x = inpL;

    ggml_tensor * inp_pos     = build_inp_pos();
    auto        * inp_attn    = build_attn_inp_kv();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        cur = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        {
            auto [Qcur, Kcur, Vcur] = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);

            Qcur = ggml_rope_ext_back(
                    ctx0, Qcur, inp_pos, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);

            Kcur = ggml_rope_ext_back(
                    ctx0, Kcur, inp_pos, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);

            Qcur = build_norm(Qcur, nullptr, nullptr, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, nullptr, nullptr, LLM_NORM_RMS, il);

            ggml_tensor * head_gain = ggml_cast(ctx0, layer.talkie_attn_head_gain, GGML_TYPE_F32);
            head_gain = ggml_reshape_3d(ctx0, head_gain, 1, n_head, 1);
            Qcur = ggml_mul(ctx0, Qcur, head_gain);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    layer.wo, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr,
                    1.0f/sqrtf(float(n_embd_head)), il);
            cb(cur, "attn_out", il);
        }

        ggml_tensor * residual = inpL;
        ggml_tensor * e_x_cur  = e_x;

        if (il == n_layer - 1 && inp_out_ids) {
            cur      = ggml_get_rows(ctx0, cur,      inp_out_ids);
            residual = ggml_get_rows(ctx0, residual, inp_out_ids);
            e_x_cur  = ggml_get_rows(ctx0, e_x_cur,  inp_out_ids);
        }

        cur = ggml_mul(ctx0, cur, ggml_cast(ctx0, layer.talkie_attn_gain, GGML_TYPE_F32));
        cb(cur, "attn_gain", il);

        cur = ggml_add(ctx0, residual, cur);
        cb(cur, "attn_resid", il);

        ggml_tensor * ffn_inp = cur;

        cur = build_norm(ffn_inp, nullptr, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
                layer.ffn_up,   nullptr, nullptr,
                layer.ffn_gate, nullptr, nullptr,
                layer.ffn_down, nullptr, nullptr,
                nullptr,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_mul(ctx0, cur, ggml_cast(ctx0, layer.talkie_mlp_gain, GGML_TYPE_F32));
        cb(cur, "mlp_gain", il);

        cur = ggml_add(ctx0, ffn_inp, cur);
        cb(cur, "mlp_resid", il);

        ggml_tensor * embed_skip = ggml_mul(ctx0, e_x_cur, ggml_cast(ctx0, layer.talkie_embed_skip, GGML_TYPE_F32));
        cb(embed_skip, "embed_skip", il);

        cur = ggml_add(ctx0, cur, embed_skip);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cur = ggml_mul(ctx0, cur, ggml_cast(ctx0, model.talkie_output_gain, GGML_TYPE_F32));

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
