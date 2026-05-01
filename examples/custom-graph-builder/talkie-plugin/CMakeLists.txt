add_library(lgb-talkie-plugin MODULE talkie_plugin.cpp)
target_include_directories(lgb-talkie-plugin PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(lgb-talkie-plugin PRIVATE cxx_std_17)

# Keep the filename simple for LLAMA_CUSTOM_ARCH_PLUGIN=/path/to/lgb-talkie-plugin.*
set_target_properties(lgb-talkie-plugin PROPERTIES PREFIX "")
