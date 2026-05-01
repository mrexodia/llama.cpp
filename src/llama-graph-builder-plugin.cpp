#include "llama-graph-builder-plugin.h"

#include "llama-graph-builder-api.h"
#include "llama-impl.h"

#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>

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
constexpr uint32_t LGB_PLUGIN_LOG_MAX_LEN = 64u * 1024u;

const char * lgb_status_name(int status) {
    switch (status) {
        case LGB_OK:                      return "LGB_OK";
        case LGB_ERR_UNSUPPORTED_ABI:     return "LGB_ERR_UNSUPPORTED_ABI";
        case LGB_ERR_INVALID_ARGUMENT:    return "LGB_ERR_INVALID_ARGUMENT";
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

        api = {};
        api.abi_version = LGB_ABI_VERSION;
        api.log = lgb_host_log;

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

private:
    void close() {
        if (handle != nullptr) {
            lgb_native_library_close(handle);
            handle = nullptr;
        }
        init_fn = nullptr;
        api = {};
    }

    lgb_native_library_handle handle = nullptr;
    lgb_plugin_init_fn init_fn = nullptr;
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
