add_library(lgb-llama-dense-plugin MODULE llama_dense_plugin.cpp)
target_include_directories(lgb-llama-dense-plugin PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(lgb-llama-dense-plugin PRIVATE cxx_std_17)
set_target_properties(lgb-llama-dense-plugin PROPERTIES PREFIX "")
