#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LGB_ABI_VERSION 6u
#define LGB_HPARAM_LAYER_GLOBAL UINT32_MAX

#define LGB_LIMIT_MAX_TENSOR_NAME 4096u
#define LGB_LIMIT_MAX_PATTERN_LEN 4096u
#define LGB_LIMIT_MAX_LOG_LEN     (64u*1024u)

typedef uint32_t lgb_context;
typedef uint32_t lgb_tensor;
typedef uint32_t lgb_value;
typedef uint32_t lgb_shape;
typedef uint32_t lgb_f32;

typedef enum lgb_status {
    LGB_OK = 0,
    LGB_ERR_UNSUPPORTED_ABI = 1,
    LGB_ERR_INVALID_ARGUMENT = 2,
    LGB_ERR_INVALID_CONTEXT = 3,
    LGB_ERR_INVALID_HANDLE = 4,
    LGB_ERR_MISSING_TENSOR = 5,
    LGB_ERR_SHAPE_MISMATCH = 6,
    LGB_ERR_UNSUPPORTED_OP = 7,
    LGB_ERR_LIMIT_EXCEEDED = 8,
    LGB_ERR_INTERNAL = 9,
} lgb_status;

typedef enum lgb_log_level {
    LGB_LOG_DEBUG = 0,
    LGB_LOG_INFO  = 1,
    LGB_LOG_WARN  = 2,
    LGB_LOG_ERROR = 3,
} lgb_log_level;

typedef enum lgb_tensor_layer_role {
    LGB_TENSOR_LAYER_INPUT     = 0,
    LGB_TENSOR_LAYER_REPEATING = 1,
    LGB_TENSOR_LAYER_OUTPUT    = 2,
} lgb_tensor_layer_role;

typedef enum lgb_op_hint {
    LGB_OP_HINT_NONE     = 0,
    LGB_OP_HINT_GET_ROWS = 1,
    LGB_OP_HINT_MUL_MAT  = 2,
    LGB_OP_HINT_MUL      = 3,
    LGB_OP_HINT_ADD      = 4,
} lgb_op_hint;

typedef enum lgb_tensor_required {
    LGB_TENSOR_REQUIRED = 0,
    LGB_TENSOR_OPTIONAL = 1,
} lgb_tensor_required;

typedef enum lgb_hparam_key {
    LGB_HPARAM_N_LAYER = 0,
    LGB_HPARAM_N_EMBD,
    LGB_HPARAM_N_VOCAB,
    LGB_HPARAM_N_FF,
    LGB_HPARAM_N_HEAD,
    LGB_HPARAM_N_HEAD_KV,
    LGB_HPARAM_N_EMBD_HEAD_K,
    LGB_HPARAM_N_EMBD_HEAD_V,
    LGB_HPARAM_N_ROT,
    LGB_HPARAM_N_CTX_ORIG,
    LGB_HPARAM_NORM_RMS_EPS,
} lgb_hparam_key;

typedef struct lgb_shape_desc {
    uint32_t n_dims;
    int64_t  ne[4];
} lgb_shape_desc;

typedef struct lgb_tensor_decl {
    lgb_shape_desc        shape;
    lgb_tensor_layer_role role;
    lgb_op_hint           op_hint;
    lgb_tensor_required   required;
} lgb_tensor_decl;

typedef struct lgb_api {
    uint32_t abi_version;

    void (*log)(lgb_context ctx, lgb_log_level level, const char * msg, uint32_t len);
    void (*set_error)(lgb_context ctx, const char * msg, uint32_t len);
    int  (*has_error)(lgb_context ctx);

    int (*declare_tensor)(lgb_context ctx, const char * name, uint32_t name_len, const lgb_tensor_decl * decl);
    int (*declare_tensor_0)(lgb_context ctx, const char * name, uint32_t name_len, const lgb_tensor_decl * decl);
    int (*declare_tensor_1)(lgb_context ctx, const char * pattern, uint32_t pattern_len, uint32_t i, const lgb_tensor_decl * decl);
    int (*declare_tensor_2)(lgb_context ctx, const char * pattern, uint32_t pattern_len, uint32_t i, uint32_t j, const lgb_tensor_decl * decl);

    // Use LGB_HPARAM_LAYER_GLOBAL for global values. For layer-sensitive keys,
    // LGB_HPARAM_LAYER_GLOBAL is treated as layer 0.
    uint32_t (*hparam_u32)(lgb_context ctx, lgb_hparam_key key, uint32_t layer, uint32_t default_value);
    lgb_f32  (*hparam_f32)(lgb_context ctx, lgb_hparam_key key, uint32_t layer, lgb_f32 default_value);

    lgb_tensor (*tensor_0)(lgb_context ctx, const char * name, uint32_t name_len);
    lgb_tensor (*tensor_1)(lgb_context ctx, const char * pattern, uint32_t pattern_len, uint32_t i);
    lgb_tensor (*tensor_2)(lgb_context ctx, const char * pattern, uint32_t pattern_len, uint32_t i, uint32_t j);
    lgb_tensor (*tensor_optional_0)(lgb_context ctx, const char * name, uint32_t name_len);
    lgb_tensor (*tensor_optional_1)(lgb_context ctx, const char * pattern, uint32_t pattern_len, uint32_t i);
    int        (*tensor_is_valid)(lgb_context ctx, lgb_tensor tensor);
    lgb_value  (*tensor_value)(lgb_context ctx, lgb_tensor tensor);

    lgb_value (*input_embedding)(lgb_context ctx, lgb_tensor tok_embd);
    lgb_value (*input_pos)(lgb_context ctx);
    lgb_value (*input_out_ids)(lgb_context ctx);

    lgb_value (*linear)(lgb_context ctx, lgb_tensor weight, lgb_value x);
    lgb_value (*rms_norm)(lgb_context ctx, lgb_value x, lgb_f32 eps);
    lgb_value (*rms_norm_w)(lgb_context ctx, lgb_value x, lgb_tensor weight, lgb_f32 eps);
    lgb_value (*reshape_3d)(lgb_context ctx, lgb_value x, int64_t ne0, int64_t ne1, int64_t ne2);
    lgb_value (*cast_f32)(lgb_context ctx, lgb_value x);
    lgb_value (*add)(lgb_context ctx, lgb_value a, lgb_value b);
    lgb_value (*mul)(lgb_context ctx, lgb_value a, lgb_value b);
    lgb_value (*silu)(lgb_context ctx, lgb_value x);
    lgb_value (*get_rows)(lgb_context ctx, lgb_value x, lgb_value rows);
    lgb_value (*rope_ext)(lgb_context ctx, lgb_value x, lgb_value pos, uint32_t n_rot);
    lgb_value (*rope_ext_back)(lgb_context ctx, lgb_value x, lgb_value pos, uint32_t n_rot);
    lgb_value (*self_attn_kv)(lgb_context ctx, uint32_t layer, lgb_value q, lgb_value k, lgb_value v, lgb_tensor wo, lgb_f32 scale);
    lgb_value (*apply_cvec)(lgb_context ctx, lgb_value x, uint32_t layer);

    void (*return_embd)(lgb_context ctx, lgb_value x);
    void (*return_logits)(lgb_context ctx, lgb_value x);
    void (*mark)(lgb_context ctx, lgb_value value, const char * name, uint32_t name_len, int32_t layer);

    lgb_f32 (*f32_from_bits)(uint32_t bits);
    lgb_f32 (*f32_rsqrt_u32)(lgb_context ctx, uint32_t x);
} lgb_api;

typedef int (*lgb_plugin_init_fn)(const lgb_api * api, uint32_t abi_version);
typedef int (*lgb_plugin_declare_model_fn)(lgb_context ctx);
typedef int (*lgb_plugin_build_graph_fn)(lgb_context ctx);

#ifdef __cplusplus
}
#endif
