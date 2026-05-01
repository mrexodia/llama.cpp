#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LGB_ABI_VERSION 2u
#define LGB_HPARAM_LAYER_GLOBAL UINT32_MAX

typedef uint32_t lgb_context;
typedef uint32_t lgb_tensor;
typedef uint32_t lgb_value;
typedef uint32_t lgb_shape;
typedef uint32_t lgb_f32;

typedef enum lgb_status {
    LGB_OK = 0,
    LGB_ERR_UNSUPPORTED_ABI = 1,
    LGB_ERR_INVALID_ARGUMENT = 2,
    LGB_ERR_INTERNAL = 3,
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

    int (*declare_tensor)(lgb_context ctx, const char * name, uint32_t name_len, const lgb_tensor_decl * decl);
    int (*declare_tensor_0)(lgb_context ctx, const char * name, uint32_t name_len, const lgb_tensor_decl * decl);
    int (*declare_tensor_1)(lgb_context ctx, const char * pattern, uint32_t pattern_len, uint32_t i, const lgb_tensor_decl * decl);
    int (*declare_tensor_2)(lgb_context ctx, const char * pattern, uint32_t pattern_len, uint32_t i, uint32_t j, const lgb_tensor_decl * decl);

    // Use LGB_HPARAM_LAYER_GLOBAL for global values. For layer-sensitive keys,
    // LGB_HPARAM_LAYER_GLOBAL is treated as layer 0.
    uint32_t (*hparam_u32)(lgb_context ctx, lgb_hparam_key key, uint32_t layer, uint32_t default_value);
    lgb_f32  (*hparam_f32)(lgb_context ctx, lgb_hparam_key key, uint32_t layer, lgb_f32 default_value);
} lgb_api;

typedef int (*lgb_plugin_init_fn)(const lgb_api * api, uint32_t abi_version);
typedef int (*lgb_plugin_declare_model_fn)(lgb_context ctx);
typedef int (*lgb_plugin_build_graph_fn)(lgb_context ctx);

#ifdef __cplusplus
}
#endif
