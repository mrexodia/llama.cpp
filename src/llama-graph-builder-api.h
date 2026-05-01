#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LGB_ABI_VERSION 1u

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

typedef struct lgb_api {
    uint32_t abi_version;

    void (*log)(lgb_context ctx, lgb_log_level level, const char * msg, uint32_t len);
} lgb_api;

typedef int (*lgb_plugin_init_fn)(const lgb_api * api, uint32_t abi_version);
typedef int (*lgb_plugin_declare_model_fn)(lgb_context ctx);
typedef int (*lgb_plugin_build_graph_fn)(lgb_context ctx);

#ifdef __cplusplus
}
#endif
